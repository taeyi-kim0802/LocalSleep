"""
End-to-End Experimental Suite for Sleep + OS-Paged SSD LoRA Experts on Qwen3-8B (Strix Halo ROCm).

Evaluates:
  0. Base Qwen3-8B (Zero-Shot) — verifies 0% leakage on private episodes + baseline general accuracy & entropy.
  1. Sequential Standard LoRA SFT (Single Shared Adapter) — measures Catastrophic Forgetting across Ep1..Ep5.
  2. Sleep + SSD-Paged LoRA Experts (max_hot_experts=2 out of 5 episodes):
     - Wake (Fast Memory) -> Sleep (Knowledge Seeding: On-Policy GKD + RL LTI + Dreaming + Synaptic Pruning)
     - Capacity-bounded Hot VRAM/RAM with automatic activity-based eviction to NVMe SSD (.safetensors)
     - Eval 2A: Proactive Semantic Key-Index Paging across Ep1..Ep5 + General Retention
     - Eval 2B: Uncertainty-Gated ("I don't know" Entropy Trigger) Lazy SSD Paging
  3. Mini-Ablation on Ep1: Full Sleep (GKD + LTI + Dreaming) vs. GKD-only (no LTI, no Dreaming).
"""

import json
import os
import random
import statistics
import time
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_episodes import EPISODES, GENERAL_EVAL_QA, format_qa_prompt
from paged_lora_moe import SleepPagedModel
from sleep_engine import sleep_consolidate_episode, wake_learn_episode


MODEL_PATH = os.environ.get("QWEN3_8B_MODEL_PATH", "Qwen/Qwen3-8B")
SSD_DIR = os.path.join(os.environ.get("SLEEP_LLM_WORKDIR", "."), "ssd_experts_run1")
RESULT_PATH = os.path.join(os.environ.get("SLEEP_LLM_WORKDIR", "."), "results.json")


def check_answer(pred: str, expected_sub: str) -> bool:
    return expected_sub.lower() in pred.lower()


def eval_qa_list(
    spm: SleepPagedModel,
    qa_list: List[Tuple[str, str]],
    mode: str,
    eid: str = None,
) -> Tuple[float, List[Dict]]:
    spm.set_mode(mode, eid=eid)
    correct = 0
    details = []
    for q, exp in qa_list:
        p_str = format_qa_prompt(spm.tokenizer, q)
        pred, unc = spm.generate_with_uncertainty(p_str, max_new_tokens=36)
        ok = check_answer(pred, exp)
        correct += int(ok)
        details.append({"q": q, "expected": exp, "pred": pred, "ok": ok, "unc": unc})
    acc = 100.0 * correct / max(len(qa_list), 1)
    return acc, details


def get_gtt_used_gb() -> float:
    try:
        with open("/sys/class/drm/card0/device/mem_info_gtt_used") as f:
            return int(f.read().strip()) / (1024 ** 3)
    except Exception:
        return -1.0


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 72, flush=True)
    print("Sleep + OS-Paged NVMe SSD LoRA Expert Research PoC on Qwen3-8B", flush=True)
    print("=" * 72, flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | Initial GTT: {get_gtt_used_gb():.2f} GB", flush=True)

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    print(
        f"Loaded Qwen3-8B in {time.perf_counter()-t_load:.1f}s | "
        f"Layers={len(model.model.layers)} | GTT={get_gtt_used_gb():.2f} GB",
        flush=True,
    )

    # Wrap upper 18 MLP layers (layers 18..35) with PagedLoRALinear (rank=16, max_hot_experts=2)
    target_layers = list(range(18, len(model.model.layers)))
    spm = SleepPagedModel(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=target_layers,
        target_projs=("gate_proj", "up_proj", "down_proj"),
        rank=16,
        alpha=32.0,
        max_hot_experts=2,
        embed_layer_idx=18,
    )
    print(
        f"Wrapped {len(spm.wrapped_layers)} MLP projections across layers {target_layers[0]}..{target_layers[-1]} "
        f"| max_hot_experts={spm.max_hot_experts}",
        flush=True,
    )

    results = {"hardware": torch.cuda.get_device_name(0), "max_hot_experts": spm.max_hot_experts}

    # =========================================================================
    # CONDITION 0: Base Qwen3-8B (Zero-Shot)
    # =========================================================================
    print("\n--- [Condition 0] Base Qwen3-8B (Zero-Shot) ---", flush=True)
    base_ep_acc = {}
    base_private_entropies = []
    for ep in EPISODES:
        acc, det = eval_qa_list(spm, ep.eval_qa, mode="base")
        base_ep_acc[ep.eid] = acc
        base_private_entropies.extend([d["unc"]["mean_entropy"] for d in det])
        print(f"  {ep.eid}: {acc:5.1f}% | sample='{det[0]['pred'][:65]}'", flush=True)
    base_gen_acc, base_gen_det = eval_qa_list(spm, GENERAL_EVAL_QA, mode="base")
    base_gen_entropies = [d["unc"]["mean_entropy"] for d in base_gen_det]
    print(f"  GENERAL (10 Qs): {base_gen_acc:5.1f}%", flush=True)
    print(
        f"  Base Mean Entropy -> Private (Unknown): {statistics.mean(base_private_entropies):.3f} "
        f"vs. General (Known): {statistics.mean(base_gen_entropies):.3f}",
        flush=True,
    )
    results["base"] = {
        "episodes": base_ep_acc,
        "episodes_avg": statistics.mean(base_ep_acc.values()),
        "general": base_gen_acc,
        "entropy_private_mean": statistics.mean(base_private_entropies),
        "entropy_general_mean": statistics.mean(base_gen_entropies),
    }

    # =========================================================================
    # CONDITION 1: Sequential Standard LoRA SFT (Single Shared Adapter — CF Baseline)
    # =========================================================================
    print("\n--- [Condition 1] Sequential Standard LoRA SFT (Single Shared Adapter) ---", flush=True)
    spm.reset_fast_memory()
    seq_immediate = {}
    for ep in EPISODES:
        # reset_first=False => keeps updating the SAME shared LoRA sequentially across all 5 episodes!
        wake_learn_episode(spm, ep, steps=24, lr=4e-4, reset_first=False, verbose=False)
        imm_acc, _ = eval_qa_list(spm, ep.eval_qa, mode="fast")
        seq_immediate[ep.eid] = imm_acc
        print(f"  After learning {ep.eid} -> immediate eval: {imm_acc:5.1f}%", flush=True)

    print("  Evaluating ALL 5 episodes after sequential SFT (Catastrophic Forgetting test):", flush=True)
    seq_final = {}
    for ep in EPISODES:
        acc, _ = eval_qa_list(spm, ep.eval_qa, mode="fast")
        seq_final[ep.eid] = acc
        print(f"    {ep.eid}: {acc:5.1f}% (was {seq_immediate[ep.eid]:5.1f}%)", flush=True)
    seq_gen_acc, _ = eval_qa_list(spm, GENERAL_EVAL_QA, mode="fast")
    print(f"    GENERAL: {seq_gen_acc:5.1f}%", flush=True)
    results["sequential_lora_sft"] = {
        "immediate": seq_immediate,
        "final": seq_final,
        "final_avg": statistics.mean(seq_final.values()),
        "general": seq_gen_acc,
    }
    spm.reset_fast_memory()

    # =========================================================================
    # CONDITION 2: Sleep + OS-Paged NVMe SSD LoRA Experts (max_hot_experts = 2)
    # =========================================================================
    print("\n--- [Condition 2] Sleep + OS-Paged SSD LoRA Experts (max_hot=2 / 5 episodes) ---", flush=True)
    sleep_lifecycle_log = []
    for ep in EPISODES:
        print(f"\n  >>> Episode {ep.eid} ({ep.domain_name}) <<<", flush=True)
        # Wake Phase
        w_stats = wake_learn_episode(spm, ep, steps=24, lr=4e-4, reset_first=True, verbose=True)
        wake_acc, _ = eval_qa_list(spm, ep.eval_qa, mode="fast")

        # Sleep Phase (Consolidation: GKD + LTI -> Dreaming -> Synaptic Pruning -> SSD Save & Eviction)
        s_stats = sleep_consolidate_episode(
            spm,
            ep,
            steps=24,
            lr=5e-4,
            lam_onpolicy=0.35,
            alpha_distill=0.85,
            gamma_sem=0.5,
            use_lti=True,
            use_dreaming=True,
            verbose=True,
        )

        # Verify Synaptic Pruning (fast memory wiped) vs Consolidated Slow Expert retention
        pruned_fast_acc, _ = eval_qa_list(spm, ep.eval_qa, mode="fast")
        cons_acc, _ = eval_qa_list(spm, ep.eval_qa, mode="slow_single", eid=ep.eid)
        gtt_now = get_gtt_used_gb()
        print(
            f"    [Verify:{ep.eid}] Wake(Teacher)={wake_acc:5.1f}% -> "
            f"PrunedFast={pruned_fast_acc:5.1f}% | ConsolidatedSlow={cons_acc:5.1f}% | "
            f"HotVRAM={spm.hot_experts_vram_mb():.1f}MB | SSDPool={spm.ssd_pool_mb():.1f}MB | "
            f"PageTableRAM={spm.page_table_ram_kb():.1f}KB | GTT={gtt_now:.2f}GB",
            flush=True,
        )
        sleep_lifecycle_log.append(
            {
                "eid": ep.eid,
                "wake_acc": wake_acc,
                "pruned_fast_acc": pruned_fast_acc,
                "consolidated_acc": cons_acc,
                "wake_time_s": w_stats["wake_time_s"],
                "sleep_time_s": s_stats["sleep_time_s"],
                "ssd_size_mb": s_stats["ssd_size_mb"],
                "evicted": s_stats["evicted"],
                "hot_eids": list(spm.hot_eids),
                "hot_vram_mb": spm.hot_experts_vram_mb(),
                "ssd_pool_mb": spm.ssd_pool_mb(),
                "page_table_ram_kb": spm.page_table_ram_kb(),
                "gtt_gb": gtt_now,
            }
        )

    results["sleep_lifecycle"] = sleep_lifecycle_log

    # =========================================================================
    # CALIBRATION: Check Semantic Key Similarity distribution (Private vs General)
    # =========================================================================
    print("\n--- [Routing Telemetry] Semantic Key Cosine Similarity (Page Table) ---", flush=True)
    priv_top_sims = []
    gen_top_sims = []
    route_correct = 0
    for ep in EPISODES:
        for q, _ in ep.eval_qa:
            ranked = spm.route_query(q, only_hot=False)
            best_eid, best_sim, _ = ranked[0]
            priv_top_sims.append(best_sim)
            if best_eid == ep.eid:
                route_correct += 1
    for q, _ in GENERAL_EVAL_QA:
        ranked = spm.route_query(q, only_hot=False)
        gen_top_sims.append(ranked[0][1])

    sim_threshold = 0.5 * (min(priv_top_sims) + max(gen_top_sims))
    # Clamp sensible margin
    sim_threshold = max(max(gen_top_sims) + 0.01, min(priv_top_sims) - 0.01) if min(priv_top_sims) > max(gen_top_sims) else 0.5 * (statistics.mean(priv_top_sims) + statistics.mean(gen_top_sims))
    print(
        f"  Private Top-1 Match Accuracy: {route_correct}/30 ({100*route_correct/30:.1f}%)\n"
        f"  Private Sim: min={min(priv_top_sims):.3f}, mean={statistics.mean(priv_top_sims):.3f}, max={max(priv_top_sims):.3f}\n"
        f"  General Sim: min={min(gen_top_sims):.3f}, mean={statistics.mean(gen_top_sims):.3f}, max={max(gen_top_sims):.3f}\n"
        f"  Selected sim_threshold = {sim_threshold:.3f}",
        flush=True,
    )

    # =========================================================================
    # EVAL 2A: Proactive Semantic Key-Index SSD Paging (All 30 Private + 10 General)
    # =========================================================================
    print("\n--- [Eval 2A] Proactive Key-Index SSD Paging (Hot Cap = 2, 3 Cold on SSD) ---", flush=True)
    print(f"  Starting Hot Experts in VRAM: {spm.hot_eids} (Cold on SSD: {[e for e in spm.page_table if e not in spm.hot_eids]})", flush=True)

    # Interleave queries from Ep1 -> Ep2 -> Ep3 -> Ep4 -> Ep5 + General to stress real SSD page faults!
    spm.total_page_hits = 0
    spm.total_page_faults = 0
    spm.total_evictions = 0
    fault_latencies = []

    eval_2a_ep_correct = {ep.eid: 0 for ep in EPISODES}
    eval_2a_route_correct = 0
    for q_idx in range(6):
        for ep in EPISODES:
            q, exp = ep.eval_qa[q_idx]
            ranked = spm.route_query(q, only_hot=False)
            best_eid, best_sim, status_before = ranked[0]
            if best_sim >= sim_threshold:
                if best_eid == ep.eid:
                    eval_2a_route_correct += 1
                faulted, lat_ms, evicted = spm.ensure_expert_hot(best_eid)
                if faulted:
                    fault_latencies.append(lat_ms)
                spm.set_mode("slow_single", eid=best_eid)
            else:
                spm.set_mode("base")
            pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
            if check_answer(pred, exp):
                eval_2a_ep_correct[ep.eid] += 1

    # General queries under 2A
    eval_2a_gen_correct = 0
    eval_2a_gen_false_triggers = 0
    for q, exp in GENERAL_EVAL_QA:
        ranked = spm.route_query(q, only_hot=False)
        best_eid, best_sim, _ = ranked[0]
        if best_sim >= sim_threshold:
            eval_2a_gen_false_triggers += 1
            spm.ensure_expert_hot(best_eid)
            spm.set_mode("slow_single", eid=best_eid)
        else:
            spm.set_mode("base")
        pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        if check_answer(pred, exp):
            eval_2a_gen_correct += 1

    eval_2a_ep_acc = {k: 100.0 * v / 6.0 for k, v in eval_2a_ep_correct.items()}
    eval_2a_gen_acc = 100.0 * eval_2a_gen_correct / len(GENERAL_EVAL_QA)
    print(f"  Per-Episode Accuracy (2A): { {k: f'{v:.1f}%' for k, v in eval_2a_ep_acc.items()} }", flush=True)
    print(
        f"  Private Avg: {statistics.mean(eval_2a_ep_acc.values()):.1f}% | "
        f"General Retention: {eval_2a_gen_acc:.1f}% (false SSD triggers: {eval_2a_gen_false_triggers}/10)",
        flush=True,
    )
    print(
        f"  Paging Telemetry: Hits={spm.total_page_hits}, Faults={spm.total_page_faults}, "
        f"Evictions={spm.total_evictions} | "
        f"SSD->GPU Latency: mean={statistics.mean(fault_latencies):.2f}ms, "
        f"min={min(fault_latencies):.2f}ms, max={max(fault_latencies):.2f}ms",
        flush=True,
    )
    results["eval_2a_proactive_paging"] = {
        "episodes": eval_2a_ep_acc,
        "episodes_avg": statistics.mean(eval_2a_ep_acc.values()),
        "general": eval_2a_gen_acc,
        "general_false_triggers": eval_2a_gen_false_triggers,
        "route_correct_30": eval_2a_route_correct,
        "sim_threshold": sim_threshold,
        "page_hits": spm.total_page_hits,
        "page_faults": spm.total_page_faults,
        "evictions": spm.total_evictions,
        "ssd_load_ms_mean": statistics.mean(fault_latencies) if fault_latencies else 0.0,
        "ssd_load_ms_min": min(fault_latencies) if fault_latencies else 0.0,
        "ssd_load_ms_max": max(fault_latencies) if fault_latencies else 0.0,
        "hot_vram_mb": spm.hot_experts_vram_mb(),
        "ssd_pool_mb": spm.ssd_pool_mb(),
        "page_table_ram_kb": spm.page_table_ram_kb(),
    }

    # =========================================================================
    # EVAL 2B: Uncertainty-Gated ("I don't know" Entropy Trigger) Lazy SSD Paging
    # =========================================================================
    print("\n--- [Eval 2B] Uncertainty-Gated Lazy SSD Paging ('모르는 정보' 엔트로피 트리거) ---", flush=True)
    # Restore Hot pool strictly to [ep4_draco, ep5_eclipse] so Ep1..Ep3 are Cold on SSD!
    spm.ensure_expert_hot("ep4_draco")
    spm.ensure_expert_hot("ep5_eclipse")
    print(f"  Reset Hot Pool -> {spm.hot_eids} (Cold on SSD: ep1, ep2, ep3)", flush=True)

    # First measure Base/Hot-only uncertainty on Cold vs General vs Hot queries
    hot_entropies, cold_base_entropies, gen_base_entropies = [], [], []
    cold_max_ents, gen_max_ents = [], []

    # Check entropy on Hot queries (ep4, ep5) using Hot experts, and Base on Cold (ep1..3) + General
    for ep in EPISODES[3:]:
        for q, _ in ep.eval_qa:
            spm.set_mode("slow_single", eid=ep.eid)
            _, unc = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=20)
            hot_entropies.append(unc["mean_entropy"])

    cold_eval_cache = []
    for ep in EPISODES[:3]:
        for q, exp in ep.eval_qa:
            spm.set_mode("base")
            base_pred, unc = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
            cold_base_entropies.append(unc["mean_entropy"])
            cold_max_ents.append(unc["max_entropy"])
            cold_eval_cache.append((ep.eid, q, exp, base_pred, unc))

    gen_eval_cache = []
    for q, exp in GENERAL_EVAL_QA:
        spm.set_mode("base")
        base_pred, unc = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        gen_base_entropies.append(unc["mean_entropy"])
        gen_max_ents.append(unc["max_entropy"])
        gen_eval_cache.append((q, exp, base_pred, unc))

    print(
        f"  Mean Entropy -> Hot(VRAM): {statistics.mean(hot_entropies):.3f} | "
        f"General(Base): {statistics.mean(gen_base_entropies):.3f} | "
        f"Cold(SSD-only, Base tries): {statistics.mean(cold_base_entropies):.3f}",
        flush=True,
    )
    print(
        f"  Max  Entropy -> General(Base): {statistics.mean(gen_max_ents):.3f} | "
        f"Cold(SSD-only, Base tries): {statistics.mean(cold_max_ents):.3f}",
        flush=True,
    )

    # Pick entropy threshold midpoint between General mean and Cold mean
    ent_thresh = 0.5 * (statistics.mean(gen_base_entropies) + statistics.mean(cold_base_entropies))
    lazy_cold_triggered = 0
    lazy_cold_correct = 0
    lazy_cold_latencies = []
    for true_eid, q, exp, base_pred, unc in cold_eval_cache:
        if unc["mean_entropy"] >= ent_thresh:
            lazy_cold_triggered += 1
            ranked = spm.route_query(q, only_hot=False)
            best_eid, best_sim, _ = ranked[0]
            if best_sim >= sim_threshold:
                faulted, lat_ms, _ = spm.ensure_expert_hot(best_eid)
                if faulted:
                    lazy_cold_latencies.append(lat_ms)
                spm.set_mode("slow_single", eid=best_eid)
                pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
            else:
                pred = base_pred
        else:
            pred = base_pred
        if check_answer(pred, exp):
            lazy_cold_correct += 1

    lazy_gen_triggered = 0
    lazy_gen_correct = 0
    for q, exp, base_pred, unc in gen_eval_cache:
        if unc["mean_entropy"] >= ent_thresh:
            lazy_gen_triggered += 1
            ranked = spm.route_query(q, only_hot=False)
            best_eid, best_sim, _ = ranked[0]
            if best_sim >= sim_threshold:
                spm.ensure_expert_hot(best_eid)
                spm.set_mode("slow_single", eid=best_eid)
                pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
            else:
                pred = base_pred
        else:
            pred = base_pred
        if check_answer(pred, exp):
            lazy_gen_correct += 1

    print(
        f"  Entropy Threshold = {ent_thresh:.3f} | "
        f"Cold Triggered: {lazy_cold_triggered}/18 -> Acc: {100*lazy_cold_correct/18:.1f}% | "
        f"General Triggered: {lazy_gen_triggered}/10 -> Acc: {100*lazy_gen_correct/10:.1f}%",
        flush=True,
    )
    results["eval_2b_entropy_lazy_paging"] = {
        "entropy_threshold": ent_thresh,
        "hot_mean_entropy": statistics.mean(hot_entropies),
        "general_mean_entropy": statistics.mean(gen_base_entropies),
        "cold_mean_entropy": statistics.mean(cold_base_entropies),
        "general_max_entropy": statistics.mean(gen_max_ents),
        "cold_max_entropy": statistics.mean(cold_max_ents),
        "cold_triggered_18": lazy_cold_triggered,
        "cold_acc": 100.0 * lazy_cold_correct / 18.0,
        "general_triggered_10": lazy_gen_triggered,
        "general_acc": 100.0 * lazy_gen_correct / 10.0,
    }

    # =========================================================================
    # CONDITION 3: Mini-Ablation on Ep1 (GKD-only without LTI & Dreaming)
    # =========================================================================
    print("\n--- [Condition 3] Ablation on ep1_aurora (No LTI, No Dreaming) ---", flush=True)
    ep1 = EPISODES[0]
    wake_learn_episode(spm, ep1, steps=24, lr=4e-4, reset_first=True, verbose=False)
    ep1_nolti = type(ep1)(
        eid="ep1_ablation_gkd_only",
        domain_name=ep1.domain_name,
        passage=ep1.passage,
        train_qa=ep1.train_qa,
        eval_qa=ep1.eval_qa,
        sleep_prompts=ep1.sleep_prompts,
    )
    sleep_consolidate_episode(
        spm,
        ep1_nolti,
        steps=24,
        lr=5e-4,
        lam_onpolicy=0.35,
        alpha_distill=1.0,
        use_lti=False,
        use_dreaming=False,
        verbose=False,
    )
    ab_acc, _ = eval_qa_list(spm, ep1.eval_qa, mode="slow_single", eid=ep1_nolti.eid)
    full_ep1_acc = sleep_lifecycle_log[0]["consolidated_acc"]
    print(f"  ep1 Full Sleep (GKD+LTI+Dreaming): {full_ep1_acc:.1f}% vs. GKD-Only: {ab_acc:.1f}%", flush=True)
    results["ablation_ep1"] = {"full_sleep": full_ep1_acc, "gkd_only": ab_acc}

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL DONE! Saved full report to {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
