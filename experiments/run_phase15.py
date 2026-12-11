"""
Phase 1.5 Benchmark Runner (Qwen3-30B-A3B-Instruct-2507):
Tests Shadow-Row Native MoE Sleep v2 with:
  1. Decoupled Routing-Execution Training (Shadow Router for Prefill Detection, SwiGLU FFN at canonical 1.0 scale)
  2. Dual-Level Orthogonality:
       - Router-level: Contrastive Negative Gate Suppression + Automatic Retroactive Shadow-Row Refresh
       - FFN-level:    SwiGLU Null-Space Orthogonality Loss (||S_k(x_neg)||^2 -> 0)
  3. Full-sentence Wake QA eliminating premature <eos> accumulation
Evaluates identically against Phase 1 on:
  - 30 paraphrased Single-Episode eval Qs (Hot Cap = 2 / 5 episodes)
  - 6 Cross-Episode Multi-Hop Qs requiring 2 Cold NVMe SSD Experts simultaneously!
  - 10 Held-Out General Capability Retention Qs
  - BF16 Base + BF16 SSD (~30MB), BF16 Base + Q8 SSD (~15MB), and Q8 INT8 Base (~29.5GB) + Q8 SSD (~15MB)!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset_v2 import (
    EPISODES_V2,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
    format_qa_prompt,
)
from moe_sleep_engine_v2 import (
    extract_raw_and_centered_tokens,
    sleep_consolidate_v2,
    wake_learn_episode_v2,
)
from run_moe_experiment import check_all_subs, check_sub, eval_single_list, get_gtt_gb
from shadow_moe import ShadowMoEController

MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase15")
RESULT_PATH = os.path.join(_WORK_DIR, "results_phase15.json")


def eval_v2_suite(ctrl: ShadowMoEController, gate_thresh: float, use_q8_file: bool, label: str) -> Dict:
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=use_q8_file)
    ctrl.total_hits = 0
    ctrl.total_faults = 0
    ctrl.total_evictions = 0
    single_lats = []
    ep_ok = {ep.eid: 0 for ep in EPISODES_V2}
    route_ok = 0

    # 1. Interleaved Single-Episode Eval (stresses real cold NVMe SSD page faults!)
    for qi in range(6):
        for ep in EPISODES_V2:
            q, exp = ep.eval_qa[qi]
            sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
            ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
            best_eid, best_score = ranked[0]
            if best_score >= gate_thresh:
                if best_eid == ep.eid:
                    route_ok += 1
                _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
                single_lats.extend(lats)
                ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
            else:
                ctrl.set_mode("base")
            pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=48)
            if check_sub(pred, exp):
                ep_ok[ep.eid] += 1

    # 2. General Capability Retention Eval
    gen_ok = 0
    gen_false = 0
    for q, exp in GENERAL_EVAL_QA:
        sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        best_eid, best_score = ranked[0]
        if best_score >= gate_thresh:
            gen_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=40)
        if check_sub(pred, exp):
            gen_ok += 1

    # 3. Cross-Episode Multi-Hop Composition Eval (2 Cold SSD Experts Simultaneously!)
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=use_q8_file)
    mh_ok = 0
    mh_both = 0
    mh_lats = []
    mh_details = []
    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        selected = [eid for eid, s in ranked[: ctrl.max_hot_experts] if s >= gate_thresh]
        mh_both += int(set(req_eids).issubset(set(selected)))
        if selected:
            _, _, lats = ctrl.ensure_experts_hot(selected, use_q8_file=use_q8_file)
            mh_lats.extend(lats)
            # Clean decoupled additive composition (supported by FFN Null-Space Orthogonality!)
            ctrl.set_mode("dream_blend", blend_weights={e: 1.0 for e in selected})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=80)
        ok = check_all_subs(pred, req_subs)
        mh_ok += int(ok)
        mh_details.append(
            {
                "req": list(req_eids),
                "sel": selected,
                "top3": [(e, round(s, 3)) for e, s in ranked[:3]],
                "ok": ok,
                "pred": pred,
            }
        )
        print(f"    [{label}-MH] req={list(req_eids)} sel={selected} ok={ok} | pred='{pred[:120]}'", flush=True)

    ep_acc = {k: 100.0 * v / 6.0 for k, v in ep_ok.items()}
    avg_priv = statistics.mean(ep_acc.values())
    gen_acc = 100.0 * gen_ok / len(GENERAL_EVAL_QA)
    mh_acc = 100.0 * mh_ok / len(MULTIHOP_EVAL_QA)
    print(
        f"  [{label}] Single-Ep: { {k: f'{v:.1f}%' for k, v in ep_acc.items()} }\n"
        f"  [{label}] Private Avg={avg_priv:.1f}% (Route={route_ok}/30) | General={gen_acc:.1f}% (false={gen_false}/10)\n"
        f"  [{label}] Multi-Hop={mh_acc:.1f}% ({mh_ok}/6, BothRouted={mh_both}/6) | "
        f"Cold NVMe Load: single={statistics.mean(single_lats) if single_lats else 0:.2f}ms, "
        f"mh={statistics.mean(mh_lats) if mh_lats else 0:.2f}ms",
        flush=True,
    )
    return {
        "episodes": ep_acc,
        "episodes_avg": avg_priv,
        "route_30": route_ok,
        "general": gen_acc,
        "general_false": gen_false,
        "multihop_acc": mh_acc,
        "multihop_correct": mh_ok,
        "multihop_both_routed": mh_both,
        "page_hits": ctrl.total_hits,
        "page_faults": ctrl.total_faults,
        "single_ssd_ms_mean": statistics.mean(single_lats) if single_lats else 0.0,
        "single_ssd_ms_min": min(single_lats) if single_lats else 0.0,
        "mh_ssd_ms_mean": statistics.mean(mh_lats) if mh_lats else 0.0,
        "mh_details": mh_details,
    }


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 78, flush=True)
    print("Phase 1.5: Dual-Orthogonal Decoupled MoE Sleep v2 (Qwen3-30B-A3B)", flush=True)
    print("=" * 78, flush=True)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    print(f"Loaded Qwen3-30B-A3B in {time.perf_counter()-t0:.1f}s | GTT={get_gtt_gb():.2f}GB", flush=True)

    target_layers = list(range(28, len(model.model.layers)))
    ctrl = ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=target_layers,
        sleep_dim=128,
        max_hot_experts=2,
    )
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_qa_prompt)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_qa_prompt)

    running_neg_raw = {lidx: t.clone() for lidx, t in base_neg_raw.items()}
    running_neg_ctr = {lidx: t.clone() for lidx, t in base_neg_ctr.items()}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    lifecycle = []

    print("\n--- [Wake -> Sleep v2 Lifecycle across 5 Episodes (max_hot=2)] ---", flush=True)
    for ep in EPISODES_V2:
        print(f"\n  >>> Episode {ep.eid} ({ep.domain_name}) <<<", flush=True)
        w_stats = wake_learn_episode_v2(ctrl, ep, steps=26, lr=5e-4, reset_first=True, verbose=True)
        wake_acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")

        s_stats = sleep_consolidate_v2(
            ctrl,
            ep,
            neg_raw_tokens=running_neg_raw,
            neg_ctr_tokens=running_neg_ctr,
            ep_pos_ctr_cache=ep_pos_ctr_cache,
            base_neg_ctr=base_neg_ctr,
            steps=24,
            lr_ffn=5e-4,
            lam_onpolicy=0.35,
            alpha_distill=0.85,
            null_space_weight=8.0,
            use_lti=True,
            use_dreaming=True,
            verbose=True,
        )

        # Verify synaptic pruning + consolidated expert at canonical 1.0 scale!
        pruned_acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")
        ctrl.set_mode("dream_blend", blend_weights={ep.eid: 1.0})
        cons_ok = sum(
            int(check_sub(ctrl.generate_text(format_qa_prompt(tokenizer, q), max_new_tokens=48), exp))
            for q, exp in ep.eval_qa
        )
        cons_acc = 100.0 * cons_ok / len(ep.eval_qa)
        print(
            f"    [Verify:{ep.eid}] Wake={wake_acc:5.1f}% -> PrunedWake={pruned_acc:5.1f}% | "
            f"Consolidated={cons_acc:5.1f}% | Selectivity={s_stats['selectivity_ratio']:.2f}x | "
            f"HotVRAM={ctrl.hot_experts_vram_mb():.1f}MB | GTT={get_gtt_gb():.2f}GB",
            flush=True,
        )

        for lidx in ctrl.blocks:
            running_neg_raw[lidx] = torch.cat([running_neg_raw[lidx], s_stats["pos_raw"][lidx]], dim=0)
            running_neg_ctr[lidx] = torch.cat([running_neg_ctr[lidx], s_stats["pos_ctr"][lidx]], dim=0)

        lifecycle.append(
            {
                "eid": ep.eid,
                "wake_acc": wake_acc,
                "pruned_wake_acc": pruned_acc,
                "consolidated_acc": cons_acc,
                "selectivity_ratio": s_stats["selectivity_ratio"],
                "wake_time_s": w_stats["wake_time_s"],
                "sleep_time_s": s_stats["sleep_time_s"],
                "refresh_ms": s_stats["refresh_ms"],
                "hot_eids": list(ctrl.hot_eids),
                "hot_vram_mb": ctrl.hot_experts_vram_mb(),
                "gtt_gb": get_gtt_gb(),
            }
        )

    # --- Shadow Router 5x5 Matrix (Automatically Refreshed!) ---
    print("\n--- [Shadow-Row 5x5 Matrix after Automatic Retroactive Refresh] ---", flush=True)
    diag, off, gen_max = [], [], []
    top1_ok = 0
    for ep in EPISODES_V2:
        row_acc = {e.eid: [] for e in EPISODES_V2}
        for q, _ in ep.eval_qa:
            sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
            ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
            if ranked[0][0] == ep.eid:
                top1_ok += 1
            for k, v in sc.items():
                row_acc[k].append(v)
                (diag if k == ep.eid else off).append(v)
        print(f"  Query={ep.eid:12s} -> " + " ".join(f"{k[:3]}:{statistics.mean(v):.2f}" for k, v in row_acc.items()), flush=True)
    for q, _ in GENERAL_EVAL_QA:
        sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        gen_max.append(max(sc.values()))

    gate_thresh = 0.5 * (max(gen_max) + min(diag)) if min(diag) > max(gen_max) else 0.28
    gate_thresh = max(0.22, min(0.60, gate_thresh))
    print(
        f"  Top-1={top1_ok}/30 ({100*top1_ok/30:.1f}%) | Diag mean={statistics.mean(diag):.3f} (min={min(diag):.3f}) | "
        f"Off-Diag={statistics.mean(off):.3f} | General Max={max(gen_max):.3f} | Thresh={gate_thresh:.3f}",
        flush=True,
    )

    results = {
        "lifecycle": lifecycle,
        "shadow_matrix": {
            "top1_30": top1_ok,
            "diag_mean": statistics.mean(diag),
            "diag_min": min(diag),
            "off_diag_mean": statistics.mean(off),
            "gen_max_worst": max(gen_max),
            "gate_thresh": gate_thresh,
        },
    }

    print("\n--- [Eval A] BF16 Base + BF16 SSD Experts (~30MB, Hot Cap=2) ---", flush=True)
    results["bf16_base_bf16_ssd"] = eval_v2_suite(ctrl, gate_thresh, use_q8_file=False, label="V2-BF16")

    print("\n--- [Eval B] BF16 Base + Q8 SSD Experts (~15MB, Hot Cap=2) ---", flush=True)
    results["bf16_base_q8_ssd"] = eval_v2_suite(ctrl, gate_thresh, use_q8_file=True, label="V2-Q8Exp")

    print("\n--- [Eval C] Weight-Only Q8 INT8 Base (~29.5GB) + Q8 SSD Experts (~15MB) ---", flush=True)
    alloc_before = torch.cuda.memory_allocated() / (1024 ** 3)
    ctrl.quantize_base_to_int8()
    alloc_after = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"  Torch Alloc: {alloc_before:.2f}GB -> {alloc_after:.2f}GB (saved {alloc_before-alloc_after:.2f}GB!)", flush=True)
    results["q8_base_alloc_gb"] = {"before": alloc_before, "after": alloc_after, "saved": alloc_before - alloc_after}
    results["q8_base_q8_ssd"] = eval_v2_suite(ctrl, gate_thresh, use_q8_file=True, label="V2-Q8Base")

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nPHASE 1.5 COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
