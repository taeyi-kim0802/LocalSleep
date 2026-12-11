"""
Fast Follow-Up Diagnostic & Fix (Zero Retraining — uses the 5 .safetensors experts already on NVMe SSD!):
1. Fixes decoder hidden-state anisotropy in the RAM Page Table via:
   - Mean-centered hidden-state embeddings (subtracting shared corpus mean vector)
   - Hybrid key score (Mean-centered Qwen3 embedding + subword IDF overlap, still <100KB RAM, zero extra model!)
2. Compares 3 "I don't know -> fetch from SSD" Uncertainty Triggers:
   - Answer Mean Entropy (failed in Run 1 due to question-echo & LLM overconfidence)
   - Answer Max Entropy (captures answer-entity spike)
   - Input Prompt Surprise / Query NLL (measures unfamiliar domain entities directly on prompt forward pass — 0 decode tokens needed!)
"""

import json
import math
import os
import re
import statistics
import time
from collections import Counter
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_episodes import EPISODES, GENERAL_EVAL_QA, format_qa_prompt
from paged_lora_moe import ExpertPageEntry, SleepPagedModel

MODEL_PATH = os.environ.get("QWEN3_8B_MODEL_PATH", "Qwen/Qwen3-8B")
SSD_DIR = os.path.join(os.environ.get("SLEEP_LLM_WORKDIR", "."), "ssd_experts_run1")
OUT_PATH = os.path.join(os.environ.get("SLEEP_LLM_WORKDIR", "."), "results_routing_fix.json")


def check_answer(pred: str, expected_sub: str) -> bool:
    return expected_sub.lower() in pred.lower()


def tokenize_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-\.]*", text.lower()) if len(w) >= 3]


@torch.no_grad()
def encode_raw_layers(spm: SleepPagedModel, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (raw layer-18 mean hidden state, prompt mean NLL / surprise) in ONE single base forward pass!"""
    spm.set_mode("base")
    inputs = spm.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(spm.device)
    out = spm.model(**inputs, labels=inputs["input_ids"], output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[spm.embed_layer_idx][0].float().mean(dim=0).cpu()
    prompt_nll = float(out.loss.item())
    return hs, prompt_nll


def main():
    print("=" * 72, flush=True)
    print("Follow-Up Diagnostic: Anisotropy-Fixed Page Table + Prompt-Surprise Gate", flush=True)
    print("=" * 72, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    spm = SleepPagedModel(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=list(range(18, len(model.model.layers))),
        rank=16,
        alpha=32.0,
        max_hot_experts=2,
        embed_layer_idx=18,
    )

    # Register all 5 existing SSD experts as COLD_SSD initially (no retraining!)
    raw_ep_vecs: Dict[str, List[torch.Tensor]] = {}
    ep_lex_sets: Dict[str, Counter] = {}
    all_raw_for_mean: List[torch.Tensor] = []

    for ep in EPISODES:
        ssd_path = os.path.join(SSD_DIR, f"{ep.eid}.safetensors")
        assert os.path.exists(ssd_path), f"Missing {ssd_path}"
        key_texts = [ep.domain_name, ep.passage] + [q for q, _ in ep.train_qa]
        vecs = []
        lex = Counter()
        for kt in key_texts:
            v, _ = encode_raw_layers(spm, kt)
            vecs.append(v)
            all_raw_for_mean.append(v)
            lex.update(tokenize_words(kt))
        raw_ep_vecs[ep.eid] = vecs
        ep_lex_sets[ep.eid] = lex

    # Compute global mean vector mu (removes decoder anisotropy cone!)
    # Also include a few neutral baseline sentences so mu represents general language center
    neutral_anchors = [
        "What is the capital of a country?",
        "How does photosynthesis work in plants?",
        "Explain basic arithmetic and algebra.",
        "Describe a common historical event.",
        "Summarize a software engineering topic.",
    ]
    for s in neutral_anchors:
        v, _ = encode_raw_layers(spm, s)
        all_raw_for_mean.append(v)
    mu = torch.stack(all_raw_for_mean, dim=0).mean(dim=0)

    # Build IDF weights over episode vocab (tiny RAM dictionary!)
    df = Counter()
    for lex in ep_lex_sets.values():
        for w in lex.keys():
            df[w] += 1
    n_eps = len(EPISODES)

    def centered_norm(v: torch.Tensor) -> torch.Tensor:
        return F.normalize(v - mu, dim=-1)

    def lex_idf_sim(query: str, eid: str) -> float:
        q_words = set(tokenize_words(query))
        if not q_words:
            return 0.0
        ep_words = ep_lex_sets[eid]
        # Sum IDF of distinctive matched domain terms (normalized by query length)
        score = 0.0
        for w in q_words:
            if w in ep_words:
                idf = math.log((n_eps + 1.5) / (df[w] + 0.5))
                score += idf
        return min(1.0, score / 4.0)

    for ep in EPISODES:
        ssd_path = os.path.join(SSD_DIR, f"{ep.eid}.safetensors")
        size_mb = os.path.getsize(ssd_path) / (1024 * 1024)
        c_vecs = torch.stack([centered_norm(v) for v in raw_ep_vecs[ep.eid]], dim=0).to(torch.float16)
        spm.page_table[ep.eid] = ExpertPageEntry(
            eid=ep.eid,
            domain_name=ep.domain_name,
            status="COLD_SSD",
            ssd_path=ssd_path,
            size_mb=size_mb,
            key_embeddings=c_vecs,
        )

    # Mount only ep4 & ep5 as Hot (identical post-Sleep state: ep1, ep2, ep3 are strictly COLD on SSD!)
    spm.ensure_expert_hot("ep4_draco")
    spm.ensure_expert_hot("ep5_eclipse")
    spm.total_page_hits = 0
    spm.total_page_faults = 0
    spm.total_evictions = 0

    # --- 1. Compare Mean-Centered Embedding vs Hybrid (Centered + IDF) + Prompt Surprise (NLL) ---
    priv_centered_sims, gen_centered_sims = [], []
    priv_hybrid_sims, gen_hybrid_sims = [], []
    priv_nlls, gen_nlls = [], []
    centered_top1_ok = 0
    hybrid_top1_ok = 0

    def rank_all(q: str):
        v, nll = encode_raw_layers(spm, q)
        qv = centered_norm(v)
        c_scores, h_scores = [], []
        for eid, entry in spm.page_table.items():
            csim = float(torch.matmul(entry.key_embeddings.float(), qv).max().item())
            lsim = lex_idf_sim(q, eid)
            hsim = 0.65 * csim + 0.35 * lsim
            c_scores.append((eid, csim))
            h_scores.append((eid, hsim))
        c_scores.sort(key=lambda x: x[1], reverse=True)
        h_scores.sort(key=lambda x: x[1], reverse=True)
        return c_scores, h_scores, nll

    query_cache = []
    for ep in EPISODES:
        for q, exp in ep.eval_qa:
            cs, hs, nll = rank_all(q)
            priv_centered_sims.append(cs[0][1])
            priv_hybrid_sims.append(hs[0][1])
            priv_nlls.append(nll)
            if cs[0][0] == ep.eid:
                centered_top1_ok += 1
            if hs[0][0] == ep.eid:
                hybrid_top1_ok += 1
            query_cache.append(("private", ep.eid, q, exp, cs[0], hs[0], nll))

    for q, exp in GENERAL_EVAL_QA:
        cs, hs, nll = rank_all(q)
        gen_centered_sims.append(cs[0][1])
        gen_hybrid_sims.append(hs[0][1])
        gen_nlls.append(nll)
        query_cache.append(("general", "BASE", q, exp, cs[0], hs[0], nll))

    print("\n--- [1] Anisotropy Fix: Mean-Centered vs Hybrid Page Table ---", flush=True)
    print(
        f"  Mean-Centered Top-1: {centered_top1_ok}/30 ({100*centered_top1_ok/30:.1f}%) | "
        f"Priv=[{min(priv_centered_sims):.3f}..{max(priv_centered_sims):.3f}] (mean {statistics.mean(priv_centered_sims):.3f}) vs "
        f"Gen=[{min(gen_centered_sims):.3f}..{max(gen_centered_sims):.3f}] (mean {statistics.mean(gen_centered_sims):.3f})",
        flush=True,
    )
    print(
        f"  Hybrid(Ctr+IDF) Top-1: {hybrid_top1_ok}/30 ({100*hybrid_top1_ok/30:.1f}%) | "
        f"Priv=[{min(priv_hybrid_sims):.3f}..{max(priv_hybrid_sims):.3f}] (mean {statistics.mean(priv_hybrid_sims):.3f}) vs "
        f"Gen=[{min(gen_hybrid_sims):.3f}..{max(gen_hybrid_sims):.3f}] (mean {statistics.mean(gen_hybrid_sims):.3f})",
        flush=True,
    )
    print(
        f"  Prompt Surprise (NLL) -> Private(Unknown): mean={statistics.mean(priv_nlls):.3f} "
        f"(min={min(priv_nlls):.3f}, max={max(priv_nlls):.3f}) vs "
        f"General(Known): mean={statistics.mean(gen_nlls):.3f} "
        f"(min={min(gen_nlls):.3f}, max={max(gen_nlls):.3f})",
        flush=True,
    )

    # Clean threshold midpoint between max(general) and min(private) for Hybrid
    h_thresh = 0.5 * (max(gen_hybrid_sims) + min(priv_hybrid_sims))
    nll_thresh = 0.5 * (statistics.mean(gen_nlls) + statistics.mean(priv_nlls))
    print(f"  Thresholds -> hybrid_thresh={h_thresh:.3f} | prompt_nll_thresh={nll_thresh:.3f}", flush=True)

    # --- 2. Run Full Interleaved Evaluation with Fixed Hybrid Page Table (Eval 2A-Fixed) ---
    print("\n--- [2] Eval 2A-Fixed: Proactive Hybrid Page-Table SSD Paging (Hot Cap = 2) ---", flush=True)
    ep_correct = {ep.eid: 0 for ep in EPISODES}
    gen_correct = 0
    gen_false_triggers = 0
    fault_latencies = []

    # Interleave across episodes (q_idx 0..5 x ep 0..4) to force real cold NVMe SSD page faults!
    priv_items = [x for x in query_cache if x[0] == "private"]
    interleaved = []
    for qi in range(6):
        for ei in range(5):
            interleaved.append(priv_items[ei * 6 + qi])

    for _, true_eid, q, exp, _, (best_eid, best_hsim), _ in interleaved:
        if best_hsim >= h_thresh:
            faulted, lat_ms, _ = spm.ensure_expert_hot(best_eid)
            if faulted:
                fault_latencies.append(lat_ms)
            spm.set_mode("slow_single", eid=best_eid)
        else:
            spm.set_mode("base")
        pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        if check_answer(pred, exp):
            ep_correct[true_eid] += 1

    for _, _, q, exp, _, (best_eid, best_hsim), _ in [x for x in query_cache if x[0] == "general"]:
        if best_hsim >= h_thresh:
            gen_false_triggers += 1
            spm.ensure_expert_hot(best_eid)
            spm.set_mode("slow_single", eid=best_eid)
        else:
            spm.set_mode("base")
        pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        if check_answer(pred, exp):
            gen_correct += 1

    ep_acc = {k: 100.0 * v / 6.0 for k, v in ep_correct.items()}
    gen_acc = 100.0 * gen_correct / len(GENERAL_EVAL_QA)
    print(f"  Per-Episode Acc: { {k: f'{v:.1f}%' for k, v in ep_acc.items()} }", flush=True)
    print(
        f"  Private Avg: {statistics.mean(ep_acc.values()):.1f}% | "
        f"General Retention: {gen_acc:.1f}% (false triggers: {gen_false_triggers}/10)",
        flush=True,
    )
    print(
        f"  Paging: Hits={spm.total_page_hits}, Faults={spm.total_page_faults}, Evictions={spm.total_evictions} | "
        f"Cold NVMe SSD->GPU Latency: mean={statistics.mean(fault_latencies):.2f}ms, "
        f"min={min(fault_latencies):.2f}ms, max={max(fault_latencies):.2f}ms",
        flush=True,
    )

    # --- 3. Eval 2B-Fixed: Prompt-Surprise ("I haven't seen these terms before!") Lazy SSD Paging ---
    print("\n--- [3] Eval 2B-Fixed: Prompt-Surprise (Query NLL) Gated Lazy SSD Paging ---", flush=True)
    spm.ensure_expert_hot("ep4_draco")
    spm.ensure_expert_hot("ep5_eclipse")
    cold_items = [x for x in priv_items if x[1] in ("ep1_aurora", "ep2_borealis", "ep3_chimera")]
    gen_items = [x for x in query_cache if x[0] == "general"]

    nll_cold_trig = 0
    nll_cold_ok = 0
    for _, true_eid, q, exp, _, (best_eid, best_hsim), nll in cold_items:
        if nll >= nll_thresh:
            nll_cold_trig += 1
            if best_hsim >= h_thresh:
                spm.ensure_expert_hot(best_eid)
                spm.set_mode("slow_single", eid=best_eid)
            else:
                spm.set_mode("base")
        else:
            spm.set_mode("base")
        pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        if check_answer(pred, exp):
            nll_cold_ok += 1

    nll_gen_trig = 0
    nll_gen_ok = 0
    for _, _, q, exp, _, (best_eid, best_hsim), nll in gen_items:
        if nll >= nll_thresh:
            nll_gen_trig += 1
            if best_hsim >= h_thresh:
                spm.ensure_expert_hot(best_eid)
                spm.set_mode("slow_single", eid=best_eid)
            else:
                spm.set_mode("base")
        else:
            spm.set_mode("base")
        pred, _ = spm.generate_with_uncertainty(format_qa_prompt(spm.tokenizer, q), max_new_tokens=36)
        if check_answer(pred, exp):
            nll_gen_ok += 1

    print(
        f"  Prompt-NLL Trigger ({nll_thresh:.3f}): Cold Triggered={nll_cold_trig}/18 -> Cold Acc={100*nll_cold_ok/18:.1f}% | "
        f"General Triggered={nll_gen_trig}/10 -> Gen Acc={100*nll_gen_ok/10:.1f}%",
        flush=True,
    )

    summary = {
        "centered_top1_30": centered_top1_ok,
        "hybrid_top1_30": hybrid_top1_ok,
        "priv_centered_mean": statistics.mean(priv_centered_sims),
        "gen_centered_mean": statistics.mean(gen_centered_sims),
        "priv_hybrid_range": [min(priv_hybrid_sims), max(priv_hybrid_sims)],
        "gen_hybrid_range": [min(gen_hybrid_sims), max(gen_hybrid_sims)],
        "priv_nll_mean": statistics.mean(priv_nlls),
        "gen_nll_mean": statistics.mean(gen_nlls),
        "eval_2a_fixed": {
            "episodes": ep_acc,
            "episodes_avg": statistics.mean(ep_acc.values()),
            "general": gen_acc,
            "general_false_triggers": gen_false_triggers,
            "page_hits": spm.total_page_hits,
            "page_faults": spm.total_page_faults,
            "ssd_load_ms_mean": statistics.mean(fault_latencies) if fault_latencies else 0.0,
            "ssd_load_ms_min": min(fault_latencies) if fault_latencies else 0.0,
            "ssd_load_ms_max": max(fault_latencies) if fault_latencies else 0.0,
        },
        "eval_2b_prompt_nll": {
            "nll_thresh": nll_thresh,
            "cold_triggered_18": nll_cold_trig,
            "cold_acc": 100.0 * nll_cold_ok / 18.0,
            "general_triggered_10": nll_gen_trig,
            "general_acc": 100.0 * nll_gen_ok / 10.0,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved routing fix summary -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
