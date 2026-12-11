"""
Workshop Reinforcement Experiment W4 (Conservative Reviewer Rigor on Qwen4-35B-A3B-FP8):
1. Expands Qwen4-35B-A3B-FP8 OOD evaluation from 30 MMLU -> 100 Official MMLU across 18 subjects (+10 General = 110 OOD),
   measuring full Linear-Attn (15L) vs Indexed-Attn (5L) Shadow-Row separation on 110 OOD prompts!
2. Empirically tests BOTH hypothesized fixes for Qwen4's Multi-Hop Hyper-Connection interference (Step 3: 4/6):
   - Part A (Zero-Retrain Decode-Time Ablation on saved Step 3 Q8 SSD experts):
       (1) dream_blend (1.0 + 1.0) — Step 3 baseline (4/6)
       (2) dream_blend_damped (0.70 + 0.70) — damped Hyper-Connection residual injection
       (3) shadow_active (cutoff=0.25) — per-token Shadow-Gate weighted composition
       (4) shadow_top1_token (cutoff=0.20) — per-token Top-1 mutually exclusive Shadow-Gate routing
   - Part B (Training-Time Hyper-Connection Null-Space Regularization Fix):
       Re-consolidates the interfering episodes (`ep1_aurora`, `ep3_chimera`, `ep4_draco`) with 3x stronger
       `null_space_weight = 24.0` (vs 8.0) + 22 Sleep steps, verifying FFN selectivity lift, 100% single-ep
       preservation, and Multi-Hop accuracy under additive & gated composition!
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO_ROOT, 'src'), os.path.join(_REPO_ROOT, 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_WORK_DIR = os.environ.get('SLEEP_MOE_WORKDIR', _REPO_ROOT)

import json
import os
import random
import statistics
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from moe_dataset_v2 import (
    EPISODES_V2,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
)
from moe_sleep_engine_v2 import extract_raw_and_centered_tokens, retroactive_shadow_refresh
from qwen4_adapter import (
    Qwen4ShadowMoEController,
    format_qwen4_mmlu_prompt,
    format_qwen4_qa_prompt,
    format_qwen4_user_only,
    load_qwen4_fp8,
)
from run_moe_experiment import check_sub, get_gtt_gb
from run_phase2_step3_qwen4 import (
    check_multihop_smart,
    format_mmlu_raw,
    mmlu_match,
    sleep_consolidate_qwen4,
    wake_learn_qwen4,
)
from shadow_moe import ShadowPageEntry, ShadowSleepMoEBlock

MODEL_PATH = os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen4-35B-A3B-FP8")
OOD_200_PATH = os.path.join(_WORK_DIR, "public_ood_200.json")
SSD_STEP3_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase2_step3_qwen4")
SSD_W4_HC_DIR = os.path.join(_WORK_DIR, "ssd_experts_workshop_w4_qwen4_hc24")
RESULT_PATH = os.path.join(_WORK_DIR, "results_workshop_w4_qwen4.json")


def patch_block_for_gated_modes(blk: ShadowSleepMoEBlock):
    """Extend ShadowSleepMoEBlock.forward cleanly to support configurable cutoff & per-token Top-1 Shadow Gating."""
    orig_forward = blk.forward
    blk.gate_cutoff = 0.15

    def _ext_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if blk.mode == "shadow_active_cut":
            base_out = blk.base_moe(hidden_states)
            if not blk.allowed_eids:
                return base_out
            x_cn = blk._center_norm(hidden_states)
            out = base_out
            cut = blk.gate_cutoff
            for eid in blk.allowed_eids:
                if eid in blk.hot_experts and eid in blk.shadow_rows:
                    g = blk.shadow_rows[eid](x_cn)  # [B, T]
                    g_clean = torch.where(g >= cut, g, torch.zeros_like(g))
                    if g_clean.any():
                        out = out + g_clean.unsqueeze(-1).to(hidden_states.dtype) * blk.hot_experts[eid](hidden_states)
            return out

        elif blk.mode == "shadow_top1_token":
            base_out = blk.base_moe(hidden_states)
            active_eids = [e for e in blk.allowed_eids if e in blk.hot_experts and e in blk.shadow_rows]
            if not active_eids:
                return base_out
            x_cn = blk._center_norm(hidden_states)
            gates = torch.stack([blk.shadow_rows[e](x_cn) for e in active_eids], dim=0)  # [M, B, T]
            max_g, best_idx = gates.max(dim=0)  # [B, T]
            cut = blk.gate_cutoff
            out = base_out
            for i, eid in enumerate(active_eids):
                mask = (best_idx == i) & (max_g >= cut)
                if mask.any():
                    # Apply winner expert cleanly at canonical scale 1.0 on its winning tokens!
                    w = mask.to(hidden_states.dtype).unsqueeze(-1)
                    out = out + w * blk.hot_experts[eid](hidden_states)
            return out

        return orig_forward(hidden_states)

    blk.forward = _ext_forward


def eval_multihop_mode(
    ctrl: Qwen4ShadowMoEController,
    gate_thresh: float,
    mode_name: str,
    mode_type: str,
    scale: float = 1.0,
    cutoff: float = 0.25,
) -> Dict:
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=True)
    mh_strict, mh_smart, mh_both = 0, 0, 0
    details = []
    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        selected = [eid for eid, s in ranked[:2] if s >= gate_thresh]
        mh_both += int(set(req_eids).issubset(set(selected)))
        if selected:
            ctrl.ensure_experts_hot(selected, use_q8_file=True)
            if mode_type == "dream_blend":
                ctrl.set_mode("dream_blend", blend_weights={e: scale for e in selected})
            else:
                for blk in ctrl.blocks.values():
                    blk.gate_cutoff = cutoff
                ctrl.set_mode(mode_type, allowed_eids=selected)
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=80)
        s_ok, u_ok = check_multihop_smart(pred, req_subs)
        mh_strict += int(s_ok)
        mh_smart += int(u_ok)
        details.append({"req": list(req_eids), "sel": selected, "strict_ok": s_ok, "smart_ok": u_ok, "pred": pred})
        print(f"    [{mode_name}] req={list(req_eids)} sel={selected} ok={u_ok} | pred='{pred[:110]}'", flush=True)

    print(
        f"  => [{mode_name}] Multi-Hop={mh_smart}/6 ({100*mh_smart/6:.1f}%, strict={mh_strict}/6, BothRouted={mh_both}/6)",
        flush=True,
    )
    return {
        "mode": mode_name,
        "multihop_smart": mh_smart,
        "multihop_strict": mh_strict,
        "multihop_pct": 100.0 * mh_smart / 6.0,
        "both_routed": mh_both,
        "details": details,
    }


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 84, flush=True)
    print("Workshop Reinforcement W4: Qwen4-35B-A3B-FP8 Multi-Hop Fix + 100-MMLU OOD Rigor", flush=True)
    print("=" * 84, flush=True)

    with open(OOD_200_PATH, encoding="utf-8") as f:
        mmlu_100 = json.load(f)["mmlu_150"][:100]
    print(f"Loaded {len(mmlu_100)} Official MMLU OOD items across 18 subjects", flush=True)

    model, tokenizer = load_qwen4_fp8(MODEL_PATH)
    layers = model.model.language_model.layers
    target_layers = list(range(20, len(layers)))
    ctrl = Qwen4ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_STEP3_DIR,
        target_layers=target_layers,
        sleep_dim=128,
        max_hot_experts=2,
    )
    for blk in ctrl.blocks.values():
        patch_block_for_gated_modes(blk)

    # Calibrate layer means & reconstruct Shadow Router Rows for the 5 saved Step-3 Q8 SSD experts (ZERO test leakage!)
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_qwen4_user_only)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_qwen4_user_only)

    ep_pos_raw_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    for ep in EPISODES_V2:
        p_bf16 = os.path.join(SSD_STEP3_DIR, f"{ep.eid}_bf16.safetensors")
        p_q8 = os.path.join(SSD_STEP3_DIR, f"{ep.eid}_q8.safetensors")
        assert os.path.exists(p_q8), f"Missing {p_q8}"
        pos_texts = [ep.domain_name, ep.passage] + [q for q, _ in ep.train_qa] + ep.sleep_prompts
        pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_qwen4_user_only)
        ep_pos_raw_cache[ep.eid] = pos_raw
        ep_pos_ctr_cache[ep.eid] = pos_ctr
        init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}
        for lidx, blk in ctrl.blocks.items():
            blk.create_sleep_expert(ep.eid, init_proto=init_protos[lidx], init_bias=0.30)
            blk.evict_hot_expert(ep.eid)
        ctrl.page_table[ep.eid] = ShadowPageEntry(
            eid=ep.eid,
            domain_name=ep.domain_name,
            status="COLD_SSD",
            ssd_path_bf16=p_bf16,
            size_mb_bf16=os.path.getsize(p_bf16) / (1024 * 1024),
            ssd_path_q8=p_q8,
            size_mb_q8=os.path.getsize(p_q8) / (1024 * 1024),
        )

    retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=60, lr=1e-2, verbose=True)

    # Zero-leakage threshold calibration on train_qa + NEGATIVE_CALIB_TEXTS ONLY!
    tr_pos, nt_neg = [], []
    for ep in EPISODES_V2:
        for q, _ in ep.train_qa[:3]:
            sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
            tr_pos.append(sc[ep.eid])
    for nt in NEGATIVE_CALIB_TEXTS:
        sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(nt, format_qwen4_user_only, top_k_tokens=3)
        nt_neg.append(max(sc.values()))
    gate_thresh = max(0.24, min(0.55, 0.5 * (max(nt_neg) + min(tr_pos)) if min(tr_pos) > max(nt_neg) else 0.30))
    print(f"Calibrated Qwen4 gate_thresh (train+neutral ONLY) = {gate_thresh:.3f} (tr_min={min(tr_pos):.3f}, neg_max={max(nt_neg):.3f})", flush=True)

    results = {"gate_thresh": gate_thresh, "ood_110_layer_breakdown": {}, "part_a_decode_ablations": {}, "part_b_nullspace24": {}}

    # =========================================================================
    # [1] Expanded 110-Item Official OOD Check (100 MMLU + 10 General) + Linear vs Indexed Breakdown
    # =========================================================================
    print("\n--- [1] Expanded 110-Item OOD Rigor on Qwen4-35B-A3B-FP8 (100 MMLU + 10 General) ---", flush=True)
    ood_buckets = {"overall": [], "linear_attn": [], "indexed_attn": []}
    mmlu_false, gen_false = 0, 0
    mmlu_ok = 0

    for q, _ in GENERAL_EVAL_QA:
        sc_a, sc_l, sc_i, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
        ood_buckets["overall"].append(max(sc_a.values()))
        ood_buckets["linear_attn"].append(max(sc_l.values()))
        ood_buckets["indexed_attn"].append(max(sc_i.values()))
        if max(sc_a.values()) >= gate_thresh:
            gen_false += 1

    for idx, item in enumerate(mmlu_100):
        q_raw = format_mmlu_raw(item)
        sc_a, sc_l, sc_i, _ = ctrl.prefill_shadow_scan_detailed(q_raw, format_qwen4_user_only, top_k_tokens=3)
        ood_buckets["overall"].append(max(sc_a.values()))
        ood_buckets["linear_attn"].append(max(sc_l.values()))
        ood_buckets["indexed_attn"].append(max(sc_i.values()))
        best_eid, best_s = max(sc_a.items(), key=lambda x: x[1])
        if best_s >= gate_thresh:
            mmlu_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qwen4_mmlu_prompt(tokenizer, q_raw), max_new_tokens=6)
        mmlu_ok += int(mmlu_match(pred, item["answer_letter"]))
        if (idx + 1) % 25 == 0:
            print(f"    MMLU progress {idx+1}/100 | acc={100*mmlu_ok/(idx+1):.1f}% | false={mmlu_false}", flush=True)

    for bname, vals in ood_buckets.items():
        results["ood_110_layer_breakdown"][bname] = {
            "ood_mean": statistics.mean(vals),
            "ood_max_110": max(vals),
            "ood_p95": sorted(vals)[int(0.95 * len(vals))],
        }
        print(
            f"  [OOD-110 {bname:12s}] mean={statistics.mean(vals):.3f} | p95={results['ood_110_layer_breakdown'][bname]['ood_p95']:.3f} | max={max(vals):.3f}",
            flush=True,
        )
    results["mmlu_100_summary"] = {
        "mmlu_100_acc": 100.0 * mmlu_ok / len(mmlu_100),
        "mmlu_100_correct": f"{mmlu_ok}/{len(mmlu_100)}",
        "mmlu_false_100": mmlu_false,
        "gen_false_10": gen_false,
        "total_ood_false_110": mmlu_false + gen_false,
    }
    print(
        f"  => [Qwen4 OOD-110] Official MMLU-100 = {100*mmlu_ok/100:.1f}% ({mmlu_ok}/100) | "
        f"OOD False Triggers = {mmlu_false + gen_false}/110 ({100*(mmlu_false+gen_false)/110:.2f}%)",
        flush=True,
    )

    # =========================================================================
    # [2] Part A: Zero-Retrain Decode-Time Multi-Hop Composition Ablation (Saved Step-3 Q8 Experts)
    # =========================================================================
    print("\n--- [2] Part A: Zero-Retrain Multi-Hop Decode Composition Ablation (Qwen4-35B-A3B-FP8) ---", flush=True)
    for mname, mtype, scale, cut in (
        ("A1_dream_blend_1.0", "dream_blend", 1.0, 0.15),
        ("A2_dream_blend_0.70", "dream_blend", 0.70, 0.15),
        ("A3_shadow_active_cut0.25", "shadow_active_cut", 1.0, 0.25),
        ("A4_shadow_top1_token_cut0.20", "shadow_top1_token", 1.0, 0.20),
    ):
        results["part_a_decode_ablations"][mname] = eval_multihop_mode(ctrl, gate_thresh, mname, mtype, scale=scale, cutoff=cut)

    # =========================================================================
    # [3] Part B: Training-Time Hyper-Connection Null-Space Regularization (null_space_weight = 24.0)
    # Re-consolidate the 3 episodes involved in the 2 misses (`ep1_aurora`, `ep3_chimera`, `ep4_draco`)
    # =========================================================================
    print("\n--- [3] Part B: Training-Time Hyper-Connection Fix (null_space_weight = 24.0 on ep1, ep3, ep4) ---", flush=True)
    os.makedirs(SSD_W4_HC_DIR, exist_ok=True)
    ctrl.ssd_dir = SSD_W4_HC_DIR
    for e in list(ctrl.hot_eids):
        for blk in ctrl.blocks.values():
            blk.evict_hot_expert(e)
        ctrl.page_table[e].status = "COLD_SSD"
    ctrl.hot_eids.clear()
    torch.cuda.empty_cache()
    retrained_stats = {}
    ep_by_id = {ep.eid: ep for ep in EPISODES_V2}

    for target_eid in ("ep1_aurora", "ep3_chimera", "ep4_draco"):
        ep = ep_by_id[target_eid]
        # Build symmetric negative pool = neutral calib + ALL OTHER 4 episodes' raw tokens!
        neg_raw_for_ep = {
            lidx: torch.cat(
                [base_neg_raw[lidx]] + [ep_pos_raw_cache[other][lidx] for other in ep_by_id if other != target_eid],
                dim=0,
            )
            for lidx in ctrl.blocks
        }
        print(f"\n  >>> Re-consolidating {target_eid} with Hyper-Connection null_space_weight=24.0 <<<", flush=True)
        w_s = wake_learn_qwen4(ctrl, ep, steps=18, lr=5e-4, reset_first=True, verbose=True)
        s_s = sleep_consolidate_qwen4(
            ctrl,
            ep,
            neg_raw_tokens=neg_raw_for_ep,
            ep_pos_ctr_cache=ep_pos_ctr_cache,
            base_neg_ctr=base_neg_ctr,
            steps=22,
            lr_ffn=5e-4,
            lam_onpolicy=0.35,
            alpha_distill=0.85,
            null_space_weight=24.0,  # 3x stronger null-space orthogonality for Hyper-Connections!
            use_lti=True,
            use_dreaming=True,
            verbose=True,
        )
        # Verify single-episode accuracy stays 100%
        ctrl.set_mode("dream_blend", blend_weights={target_eid: 1.0})
        single_ok = sum(
            int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(tokenizer, q), max_new_tokens=44), exp))
            for q, exp in ep.eval_qa
        )
        retrained_stats[target_eid] = {
            "single_acc_pct": 100.0 * single_ok / len(ep.eval_qa),
            "selectivity_ratio": s_s["selectivity_ratio"],
            "pos_rms": s_s["pos_rms"],
            "neg_rms": s_s["neg_rms"],
            "sleep_time_s": s_s["sleep_time_s"],
        }
        print(
            f"    [Verify HC-24:{target_eid}] Single={100*single_ok/6:.1f}% ({single_ok}/6) | "
            f"Selectivity={s_s['selectivity_ratio']:.2f}x (pos={s_s['pos_rms']:.4f}, neg={s_s['neg_rms']:.4f})",
            flush=True,
        )

    # Re-evaluate ALL 6 Multi-Hop Qs with the HC-24 experts!
    print("\n--- [3B] Evaluating Multi-Hop on HC-24 Experts (dream_blend 1.0 & shadow_top1_token) ---", flush=True)
    b1 = eval_multihop_mode(ctrl, gate_thresh, "B1_HC24_dream_blend_1.0", "dream_blend", scale=1.0)
    b2 = eval_multihop_mode(ctrl, gate_thresh, "B2_HC24_shadow_top1_token", "shadow_top1_token", cutoff=0.20)
    results["part_b_nullspace24"] = {
        "retrained_stats": retrained_stats,
        "B1_HC24_dream_blend_1.0": b1,
        "B2_HC24_shadow_top1_token": b2,
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nWORKSHOP W4 COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
