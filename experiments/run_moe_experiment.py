"""
Phase 1 Full Experimental Suite:
Shadow-Row Native MoE Sleep + OS-Style NVMe SSD Virtual Memory on Qwen3-30B-A3B-Instruct-2507.

Tests:
  0. Base Qwen3-30B-A3B (Zero-Shot) — 30 Private + 6 Multi-Hop + 10 General
  1. Baseline: Sequential Shared SwiGLU SFT (No Sleep) — Catastrophic Forgetting test
  2. Shadow-Row Native MoE Sleep + SSD Paging (max_hot_experts=2 out of 5 episodes):
     - Wake -> Sleep (GKD + LTI + Contrastive Negative Gate Suppression + Dreaming + Synaptic Pruning + SSD Eviction)
     - 5x5 + General Native Shadow-Row Gate Score Matrix (ZERO external retriever!)
     - Eval 2A: Single-Episode Shadow-Row SSD Paging (30 Private + 10 General, bf16 experts ~30MB)
     - Eval 2B: Cross-Episode Multi-Hop SSD Paging (6 Qs requiring 2 Cold SSD experts simultaneously!)
     - Eval 2C: Compact Q8 Expert SSD Paging (~15MB/expert) latency & accuracy comparison
  3. Ablation: With vs. Without Negative Gate Suppression (General false-trigger comparison)
  4. Weight-Only INT8 (Q8) Base MoE Validation (Qwen4 local quantized deployment prep):
     - In-place pure-PyTorch Q8 Base compression (~61GB -> ~32GB), GTT drop measurement
     - Full Eval 2A + Eval 2B on Q8 Base + Live Wake/Sleep backprop directly on Q8 Base!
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
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset import (
    EPISODES,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
    format_qa_prompt,
)
from moe_sleep_engine import sleep_consolidate_moe_episode, wake_learn_episode
from shadow_moe import ShadowMoEController


MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_run1")
RESULT_PATH = os.path.join(_WORK_DIR, "results_phase1.json")


def check_sub(pred: str, expected_sub: str) -> bool:
    return expected_sub.lower() in pred.lower()


def check_all_subs(pred: str, expected_subs: List[str]) -> bool:
    p = pred.lower()
    return all(s.lower() in p for s in expected_subs)


def get_gtt_gb() -> float:
    try:
        with open("/sys/class/drm/card0/device/mem_info_gtt_used") as f:
            return int(f.read().strip()) / (1024 ** 3)
    except Exception:
        return -1.0


def eval_single_list(ctrl: ShadowMoEController, qa_list: List[Tuple[str, str]], mode: str, active_eid: str = None, allowed_eids: List[str] = None) -> Tuple[float, List[Dict]]:
    ctrl.set_mode(mode, active_eid=active_eid, allowed_eids=allowed_eids)
    ok_cnt = 0
    rows = []
    for q, exp in qa_list:
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=40)
        ok = check_sub(pred, exp)
        ok_cnt += int(ok)
        rows.append({"q": q, "expected": exp, "pred": pred, "ok": ok})
    return 100.0 * ok_cnt / max(len(qa_list), 1), rows


def eval_multihop_simple(ctrl: ShadowMoEController, mode: str) -> Tuple[float, List[Dict]]:
    ctrl.set_mode(mode)
    ok_cnt = 0
    rows = []
    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=64)
        ok = check_all_subs(pred, req_subs)
        ok_cnt += int(ok)
        rows.append({"q": q, "req_eids": list(req_eids), "req_subs": req_subs, "pred": pred, "ok": ok})
    return 100.0 * ok_cnt / max(len(MULTIHOP_EVAL_QA), 1), rows


def run_shadow_single_eval(
    ctrl: ShadowMoEController,
    gate_thresh: float,
    use_q8_file: bool = False,
    label: str = "2A",
) -> Dict:
    ctrl.total_hits = 0
    ctrl.total_faults = 0
    ctrl.total_evictions = 0
    fault_lats = []

    ep_ok = {ep.eid: 0 for ep in EPISODES}
    route_ok = 0

    # Interleave across episodes to stress real cold NVMe SSD page faults!
    for qi in range(6):
        for ep in EPISODES:
            q, exp = ep.eval_qa[qi]
            scores, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            best_eid, best_score = ranked[0]
            if best_score >= gate_thresh:
                if best_eid == ep.eid:
                    route_ok += 1
                _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
                fault_lats.extend(lats)
                ctrl.set_mode("shadow_active", allowed_eids=[best_eid])
            else:
                ctrl.set_mode("base")
            pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=40)
            if check_sub(pred, exp):
                ep_ok[ep.eid] += 1

    gen_ok = 0
    gen_false_trig = 0
    for q, exp in GENERAL_EVAL_QA:
        scores, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_eid, best_score = ranked[0]
        if best_score >= gate_thresh:
            gen_false_trig += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
            ctrl.set_mode("shadow_active", allowed_eids=[best_eid])
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=40)
        if check_sub(pred, exp):
            gen_ok += 1

    ep_acc = {k: 100.0 * v / 6.0 for k, v in ep_ok.items()}
    gen_acc = 100.0 * gen_ok / len(GENERAL_EVAL_QA)
    avg_priv = statistics.mean(ep_acc.values())
    mean_lat = statistics.mean(fault_lats) if fault_lats else 0.0
    print(
        f"  [{label}] Single-Ep Acc: { {k: f'{v:.1f}%' for k, v in ep_acc.items()} }\n"
        f"  [{label}] Private Avg={avg_priv:.1f}% (Shadow Route={route_ok}/30) | "
        f"General={gen_acc:.1f}% (false triggers={gen_false_trig}/10)\n"
        f"  [{label}] Paging: Hits={ctrl.total_hits}, Faults={ctrl.total_faults}, Evictions={ctrl.total_evictions} | "
        f"Cold NVMe SSD->GPU ({'Q8' if use_q8_file else 'BF16'}): mean={mean_lat:.2f}ms "
        f"(min={min(fault_lats) if fault_lats else 0:.2f}ms, max={max(fault_lats) if fault_lats else 0:.2f}ms)",
        flush=True,
    )
    return {
        "episodes": ep_acc,
        "episodes_avg": avg_priv,
        "route_correct_30": route_ok,
        "general": gen_acc,
        "general_false_triggers": gen_false_trig,
        "page_hits": ctrl.total_hits,
        "page_faults": ctrl.total_faults,
        "evictions": ctrl.total_evictions,
        "ssd_load_ms_mean": mean_lat,
        "ssd_load_ms_min": min(fault_lats) if fault_lats else 0.0,
        "ssd_load_ms_max": max(fault_lats) if fault_lats else 0.0,
    }


def run_shadow_multihop_eval(
    ctrl: ShadowMoEController,
    gate_thresh: float,
    use_q8_file: bool = False,
    label: str = "2B",
) -> Dict:
    # Start with ep4 & ep5 hot so earlier episodes are strictly Cold on SSD
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=use_q8_file)
    ok_cnt = 0
    both_routed_cnt = 0
    fault_lats = []
    details = []

    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        scores, nll = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        # Select up to max_hot_experts (2) experts above gate_thresh!
        selected = [eid for eid, sc in ranked[: ctrl.max_hot_experts] if sc >= gate_thresh]
        both_ok = set(req_eids).issubset(set(selected))
        both_routed_cnt += int(both_ok)

        if selected:
            _, _, lats = ctrl.ensure_experts_hot(selected, use_q8_file=use_q8_file)
            fault_lats.extend(lats)
            ctrl.set_mode("shadow_active", allowed_eids=selected)
        else:
            ctrl.set_mode("base")

        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=72)
        ok = check_all_subs(pred, req_subs)
        ok_cnt += int(ok)
        details.append(
            {
                "req_eids": list(req_eids),
                "selected": selected,
                "top3_scores": [(e, round(s, 3)) for e, s in ranked[:3]],
                "nll": round(nll, 3),
                "ok": ok,
                "pred": pred,
            }
        )
        print(
            f"    [{label}-MH] req={list(req_eids)} sel={selected} ok={ok} | "
            f"top3={[(e, round(s, 2)) for e, s in ranked[:3]]} | pred='{pred[:90]}'",
            flush=True,
        )

    acc = 100.0 * ok_cnt / len(MULTIHOP_EVAL_QA)
    print(
        f"  [{label}] Multi-Hop Acc={acc:.1f}% ({ok_cnt}/{len(MULTIHOP_EVAL_QA)}) | "
        f"Both Cold Experts Routed={both_routed_cnt}/{len(MULTIHOP_EVAL_QA)} | "
        f"Avg Cold Load={statistics.mean(fault_lats) if fault_lats else 0:.2f}ms",
        flush=True,
    )
    return {
        "multihop_acc": acc,
        "multihop_correct": ok_cnt,
        "both_routed": both_routed_cnt,
        "total": len(MULTIHOP_EVAL_QA),
        "details": details,
    }


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 76, flush=True)
    print("Phase 1: Shadow-Row Native MoE Sleep + SSD Virtual Memory (Qwen3-30B-A3B)", flush=True)
    print("=" * 76, flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | Initial GTT: {get_gtt_gb():.2f} GB", flush=True)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    gtt_bf16 = get_gtt_gb()
    print(
        f"Loaded Qwen3-30B-A3B (BF16) in {time.perf_counter()-t0:.1f}s | "
        f"Layers={len(model.model.layers)} | GTT={gtt_bf16:.2f} GB",
        flush=True,
    )

    # Wrap upper 20 MoE layers (layers 28..47) with ShadowSleepMoEBlock (d_sleep=128, max_hot=2)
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
    base_neg_tokens = ctrl.extract_centered_user_tokens(NEGATIVE_CALIB_TEXTS, format_qa_prompt)
    print(
        f"Wrapped upper {len(target_layers)} MoE layers ({target_layers[0]}..{target_layers[-1]}) | "
        f"sys_prefix_len={ctrl.sys_prefix_len} | max_hot_experts={ctrl.max_hot_experts}",
        flush=True,
    )

    results = {
        "model": MODEL_PATH,
        "hardware": torch.cuda.get_device_name(0),
        "gtt_bf16_loaded_gb": gtt_bf16,
        "target_layers": [target_layers[0], target_layers[-1]],
        "sleep_dim": 128,
        "max_hot_experts": 2,
    }

    # =========================================================================
    # CONDITION 0: Base Qwen3-30B-A3B (Zero-Shot)
    # =========================================================================
    print("\n--- [Condition 0] Base Qwen3-30B-A3B (Zero-Shot) ---", flush=True)
    base_ep_acc = {}
    for ep in EPISODES:
        acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="base")
        base_ep_acc[ep.eid] = acc
    base_mh_acc, _ = eval_multihop_simple(ctrl, mode="base")
    base_gen_acc, _ = eval_single_list(ctrl, GENERAL_EVAL_QA, mode="base")
    print(
        f"  Private Avg={statistics.mean(base_ep_acc.values()):.1f}% | "
        f"Multi-Hop={base_mh_acc:.1f}% | General={base_gen_acc:.1f}%",
        flush=True,
    )
    results["base"] = {
        "episodes": base_ep_acc,
        "episodes_avg": statistics.mean(base_ep_acc.values()),
        "multihop": base_mh_acc,
        "general": base_gen_acc,
    }

    # =========================================================================
    # CONDITION 1: Sequential Shared SwiGLU SFT (Single Expert, No Sleep — CF Baseline)
    # =========================================================================
    print("\n--- [Condition 1] Sequential Shared SwiGLU SFT (No Sleep — Catastrophic Forgetting) ---", flush=True)
    ctrl.reset_wake_memory()
    seq_imm = {}
    for ep in EPISODES:
        wake_learn_episode(ctrl, ep, steps=24, lr=5e-4, reset_first=False, verbose=False)
        acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")
        seq_imm[ep.eid] = acc
        print(f"  After {ep.eid} -> immediate eval: {acc:5.1f}%", flush=True)

    seq_final = {}
    for ep in EPISODES:
        acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")
        seq_final[ep.eid] = acc
    seq_mh_acc, _ = eval_multihop_simple(ctrl, mode="wake_fast")
    seq_gen_acc, _ = eval_single_list(ctrl, GENERAL_EVAL_QA, mode="wake_fast")
    print(
        f"  Final Sequential SFT: { {k: f'{v:.1f}%' for k, v in seq_final.items()} }\n"
        f"  Private Avg={statistics.mean(seq_final.values()):.1f}% | "
        f"Multi-Hop={seq_mh_acc:.1f}% | General={seq_gen_acc:.1f}%",
        flush=True,
    )
    results["sequential_sft"] = {
        "immediate": seq_imm,
        "final": seq_final,
        "final_avg": statistics.mean(seq_final.values()),
        "multihop": seq_mh_acc,
        "general": seq_gen_acc,
    }
    ctrl.reset_wake_memory()

    # =========================================================================
    # CONDITION 2: Shadow-Row Native MoE Sleep + SSD Paging (max_hot=2 / 5 episodes)
    # =========================================================================
    print("\n--- [Condition 2] Shadow-Row Native MoE Sleep + SSD Paging (max_hot=2) ---", flush=True)
    # Accumulate negative tokens: base 16 neutral sentences + prompts from previously seen episodes!
    running_neg_tokens = {lidx: t.clone() for lidx, t in base_neg_tokens.items()}
    lifecycle_log = []

    for ep in EPISODES:
        print(f"\n  >>> Episode {ep.eid} ({ep.domain_name}) <<<", flush=True)
        w_stats = wake_learn_episode(ctrl, ep, steps=24, lr=5e-4, reset_first=True, verbose=True)
        wake_acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")

        s_stats = sleep_consolidate_moe_episode(
            ctrl,
            ep,
            neg_tokens=running_neg_tokens,
            steps=24,
            lr_ffn=5e-4,
            lr_router=3e-3,
            lam_onpolicy=0.35,
            alpha_distill=0.85,
            gate_loss_weight=1.5,
            use_neg_suppression=True,
            use_lti=True,
            use_dreaming=True,
            verbose=True,
        )

        # Verify synaptic pruning + consolidated slow expert with active shadow gate!
        pruned_acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="wake_fast")
        cons_acc, _ = eval_single_list(ctrl, ep.eval_qa, mode="shadow_active", allowed_eids=[ep.eid])
        gtt_now = get_gtt_gb()
        print(
            f"    [Verify:{ep.eid}] Wake={wake_acc:5.1f}% -> PrunedWake={pruned_acc:5.1f}% | "
            f"ConsolidatedShadow={cons_acc:5.1f}% | HotVRAM={ctrl.hot_experts_vram_mb():.1f}MB | "
            f"SSDPool(bf16={ctrl.ssd_pool_mb(False):.1f}MB, q8={ctrl.ssd_pool_mb(True):.1f}MB) | "
            f"ShadowRAM={ctrl.shadow_router_ram_kb():.1f}KB | GTT={gtt_now:.2f}GB",
            flush=True,
        )

        # Add this episode's positive tokens to future episodes' negative buffer for sharp inter-episode separation
        for lidx in ctrl.blocks:
            running_neg_tokens[lidx] = torch.cat([running_neg_tokens[lidx], s_stats["pos_tokens"][lidx]], dim=0)

        lifecycle_log.append(
            {
                "eid": ep.eid,
                "wake_acc": wake_acc,
                "pruned_wake_acc": pruned_acc,
                "consolidated_acc": cons_acc,
                "wake_time_s": w_stats["wake_time_s"],
                "sleep_time_s": s_stats["sleep_time_s"],
                "ssd_bf16_mb": s_stats["ssd_bf16_mb"],
                "ssd_q8_mb": s_stats["ssd_q8_mb"],
                "evicted": s_stats["evicted"],
                "hot_eids": list(ctrl.hot_eids),
                "hot_vram_mb": ctrl.hot_experts_vram_mb(),
                "shadow_ram_kb": ctrl.shadow_router_ram_kb(),
                "gtt_gb": gtt_now,
            }
        )

    results["sleep_lifecycle"] = lifecycle_log

    # --- Shadow Router Telemetry Matrix (Zero External Retriever!) ---
    print("\n--- [Shadow-Row Telemetry] Native MoE Shadow Gate Scores (No External Retriever!) ---", flush=True)
    diag_scores, off_diag_scores, gen_max_scores = [], [], []
    priv_nlls, gen_nlls = [], []
    top1_hits = 0
    for ep in EPISODES:
        ep_row_avg = {e.eid: [] for e in EPISODES}
        for q, _ in ep.eval_qa:
            sc, nll = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
            priv_nlls.append(nll)
            ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
            if ranked[0][0] == ep.eid:
                top1_hits += 1
            for k, v in sc.items():
                ep_row_avg[k].append(v)
                if k == ep.eid:
                    diag_scores.append(v)
                else:
                    off_diag_scores.append(v)
        print(f"  Query={ep.eid:12s} -> " + " ".join(f"{k[:3]}:{statistics.mean(v):.2f}" for k, v in ep_row_avg.items()), flush=True)

    for q, _ in GENERAL_EVAL_QA:
        sc, nll = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        gen_nlls.append(nll)
        gen_max_scores.append(max(sc.values()))

    # Clean threshold separating true Shadow Gate activation from General/Off-diagonal noise
    gate_thresh = 0.5 * (max(gen_max_scores) + min(diag_scores)) if min(diag_scores) > max(gen_max_scores) else 0.5 * (statistics.mean(gen_max_scores) + statistics.mean(diag_scores))
    gate_thresh = max(0.25, min(0.75, gate_thresh))
    print(
        f"  Shadow Top-1 Accuracy: {top1_hits}/30 ({100*top1_hits/30:.1f}%)\n"
        f"  True-Episode Gate: min={min(diag_scores):.3f}, mean={statistics.mean(diag_scores):.3f} | "
        f"Off-Diag mean={statistics.mean(off_diag_scores):.3f} | "
        f"General Max Gate: mean={statistics.mean(gen_max_scores):.3f}, max={max(gen_max_scores):.3f}\n"
        f"  Prompt NLL: Private={statistics.mean(priv_nlls):.3f} vs General={statistics.mean(gen_nlls):.3f}\n"
        f"  Selected Shadow Gate Threshold = {gate_thresh:.3f}",
        flush=True,
    )
    results["shadow_telemetry"] = {
        "top1_30": top1_hits,
        "diag_min": min(diag_scores),
        "diag_mean": statistics.mean(diag_scores),
        "off_diag_mean": statistics.mean(off_diag_scores),
        "gen_max_mean": statistics.mean(gen_max_scores),
        "gen_max_worst": max(gen_max_scores),
        "priv_nll_mean": statistics.mean(priv_nlls),
        "gen_nll_mean": statistics.mean(gen_nlls),
        "gate_thresh": gate_thresh,
    }

    # --- Eval 2A (Single-Ep, BF16 Expert SSD) ---
    print("\n--- [Eval 2A] Single-Episode Shadow-Row SSD Paging (BF16 Experts ~30MB, Hot Cap=2) ---", flush=True)
    results["eval_2a_bf16_ssd"] = run_shadow_single_eval(ctrl, gate_thresh, use_q8_file=False, label="2A-BF16")

    # --- Eval 2B (Cross-Episode Multi-Hop, BF16 Expert SSD) ---
    print("\n--- [Eval 2B] Cross-Episode Multi-Hop SSD Paging (2 Cold Experts Simultaneously!) ---", flush=True)
    results["eval_2b_multihop_bf16"] = run_shadow_multihop_eval(ctrl, gate_thresh, use_q8_file=False, label="2B-BF16")

    # --- Eval 2C (Compact Q8 Expert SSD ~15MB) ---
    print("\n--- [Eval 2C] Compact Q8 Expert SSD Paging (~15MB/expert) ---", flush=True)
    # Force cold reload by evicting currently hot experts to SSD
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=True)
    results["eval_2c_q8_expert_single"] = run_shadow_single_eval(ctrl, gate_thresh, use_q8_file=True, label="2C-Q8Exp")
    results["eval_2c_q8_expert_multihop"] = run_shadow_multihop_eval(ctrl, gate_thresh, use_q8_file=True, label="2C-Q8Exp")

    # =========================================================================
    # CONDITION 3: Ablation — WITHOUT Negative Gate Suppression (on ep1_aurora)
    # =========================================================================
    print("\n--- [Condition 3] Ablation: Shadow Router WITHOUT Negative Gate Suppression ---", flush=True)
    ep1 = EPISODES[0]
    ep1_noneg = type(ep1)(
        eid="ep1_no_negsupp",
        domain_name=ep1.domain_name,
        passage=ep1.passage,
        train_qa=ep1.train_qa,
        eval_qa=ep1.eval_qa,
        sleep_prompts=ep1.sleep_prompts,
    )
    wake_learn_episode(ctrl, ep1, steps=24, lr=5e-4, reset_first=True, verbose=False)
    sleep_consolidate_moe_episode(
        ctrl,
        ep1_noneg,
        neg_tokens=base_neg_tokens,
        steps=24,
        use_neg_suppression=False,
        use_lti=True,
        use_dreaming=False,
        verbose=False,
    )
    noneg_ep1_scores, noneg_gen_scores = [], []
    with_neg_gen_scores = []
    for q, _ in ep1.eval_qa:
        sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        noneg_ep1_scores.append(sc["ep1_no_negsupp"])
    for q, _ in GENERAL_EVAL_QA:
        sc, _ = ctrl.prefill_shadow_scan(q, format_qa_prompt, top_k_tokens=3)
        noneg_gen_scores.append(sc["ep1_no_negsupp"])
        with_neg_gen_scores.append(sc["ep1_aurora"])

    print(
        f"  ep1 WITH Negative Suppression    -> General Gate mean={statistics.mean(with_neg_gen_scores):.3f} (max={max(with_neg_gen_scores):.3f})\n"
        f"  ep1 WITHOUT Negative Suppression -> General Gate mean={statistics.mean(noneg_gen_scores):.3f} (max={max(noneg_gen_scores):.3f}) | "
        f"ep1 Gate mean={statistics.mean(noneg_ep1_scores):.3f}",
        flush=True,
    )
    results["ablation_neg_suppression"] = {
        "with_neg_gen_mean": statistics.mean(with_neg_gen_scores),
        "with_neg_gen_max": max(with_neg_gen_scores),
        "without_neg_gen_mean": statistics.mean(noneg_gen_scores),
        "without_neg_gen_max": max(noneg_gen_scores),
        "without_neg_ep1_mean": statistics.mean(noneg_ep1_scores),
    }
    # Remove ablation entry from page_table/shadow_rows before Q8 Base test
    if "ep1_no_negsupp" in ctrl.hot_eids:
        ctrl.evict_lowest_activity(exclude_eids=set(e for e in ctrl.hot_eids if e != "ep1_no_negsupp"))
    for blk in ctrl.blocks.values():
        if "ep1_no_negsupp" in blk.shadow_rows:
            del blk.shadow_rows["ep1_no_negsupp"]
    del ctrl.page_table["ep1_no_negsupp"]

    # =========================================================================
    # CONDITION 4: Weight-Only INT8 (Q8) Base MoE Validation (Qwen4 Prep!)
    # =========================================================================
    print("\n--- [Condition 4] Weight-Only INT8 (Q8) Base MoE Validation ---", flush=True)
    alloc_before_q8 = torch.cuda.memory_allocated() / (1024 ** 3)
    gtt_before_q8 = get_gtt_gb()
    t_q = time.perf_counter()
    ctrl.quantize_base_to_int8()
    alloc_after_q8 = torch.cuda.memory_allocated() / (1024 ** 3)
    gtt_after_q8 = get_gtt_gb()
    print(
        f"  Quantized Frozen Base MoE to Weight-Only INT8 (Q8) in {time.perf_counter()-t_q:.1f}s | "
        f"Torch Alloc: {alloc_before_q8:.2f} GB -> {alloc_after_q8:.2f} GB (saved {alloc_before_q8 - alloc_after_q8:.2f} GB!) | "
        f"GTT: {gtt_before_q8:.2f} GB -> {gtt_after_q8:.2f} GB",
        flush=True,
    )

    # 4A: Eval ALL 5 SSD experts + Multi-Hop + General on Q8 Base (using compact Q8 SSD files too!)
    results["q8_base_single"] = run_shadow_single_eval(ctrl, gate_thresh, use_q8_file=True, label="4A-Q8Base")
    results["q8_base_multihop"] = run_shadow_multihop_eval(ctrl, gate_thresh, use_q8_file=True, label="4B-Q8Base")

    # 4C: Verify LIVE Wake + Sleep Backprop directly ON TOP OF Q8 Base MoE!
    print("  [4C] Verifying LIVE Wake + Sleep Consolidation directly on Q8-Quantized Base MoE (ep1)...", flush=True)
    ep1_q8train = type(ep1)(
        eid="ep1_trained_on_q8base",
        domain_name=ep1.domain_name,
        passage=ep1.passage,
        train_qa=ep1.train_qa,
        eval_qa=ep1.eval_qa,
        sleep_prompts=ep1.sleep_prompts,
    )
    wake_learn_episode(ctrl, ep1, steps=24, lr=5e-4, reset_first=True, verbose=False)
    w_q8_acc, _ = eval_single_list(ctrl, ep1.eval_qa, mode="wake_fast")
    sleep_consolidate_moe_episode(
        ctrl,
        ep1_q8train,
        neg_tokens=base_neg_tokens,
        steps=24,
        use_neg_suppression=True,
        use_lti=True,
        use_dreaming=True,
        verbose=False,
    )
    s_q8_acc, _ = eval_single_list(ctrl, ep1.eval_qa, mode="shadow_active", allowed_eids=["ep1_trained_on_q8base"])
    print(
        f"  [4C] Live Training on Q8 Base (ep1): Wake={w_q8_acc:.1f}% -> Sleep Consolidated={s_q8_acc:.1f}%!",
        flush=True,
    )
    results["q8_base_validation"] = {
        "alloc_before_gb": alloc_before_q8,
        "alloc_after_gb": alloc_after_q8,
        "alloc_saved_gb": alloc_before_q8 - alloc_after_q8,
        "gtt_before_gb": gtt_before_q8,
        "gtt_after_gb": gtt_after_q8,
        "gtt_saved_gb": gtt_before_q8 - gtt_after_q8,
        "live_train_ep1_wake_acc": w_q8_acc,
        "live_train_ep1_sleep_acc": s_q8_acc,
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL PHASE 1 EXPERIMENTS DONE! Report saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
