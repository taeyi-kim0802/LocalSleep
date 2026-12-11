"""
Workshop Reinforcement Experiment W1 (Conservative Reviewer Rigor):
Expanded 200-Item Official OOD (150 MMLU across 18 subjects + 50 GSM8K)
+ Head-to-Head against CaLLM-Style Bounded Overwrite (arXiv:2610.36994),
Training-Free Raw-Prototype Cosine Routing, and Calibrated-Threshold LoRARetriever
on Qwen3-30B-A3B (10 Public Continual Episodes = 5 SQuAD + 5 CLINC150, max_hot=2/10).

Reuses the exact 10 trained SSD experts from Step 1 (`./ssd_experts_phase2_step1/`)
with ZERO test leakage in router training or threshold calibration.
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
import re
import statistics
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset import NEGATIVE_CALIB_TEXTS
from moe_sleep_engine_v2 import extract_raw_and_centered_tokens, retroactive_shadow_refresh
from run_moe_experiment import get_gtt_gb
from run_phase2_step1 import (
    SYS_CLINC,
    SYS_GSM8K,
    SYS_MMLU,
    SYS_SQUAD,
    clinc_match,
    format_chat,
    format_user_only,
    gsm8k_match,
    mmlu_match,
    squad_match,
    timed_generate,
)
from shadow_moe import ShadowMoEController, ShadowPageEntry

MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
DATA_PATH = os.path.join(_WORK_DIR, "public_data_raw.json")
OOD_200_PATH = os.path.join(_WORK_DIR, "public_ood_200.json")
STEP1_RES_PATH = os.path.join(_WORK_DIR, "results_phase2_step1.json")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase2_step1")
RESULT_PATH = os.path.join(_WORK_DIR, "results_workshop_w1.json")


def format_mmlu_raw(item: Dict) -> str:
    letters = ["A", "B", "C", "D"]
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
    return f"{item['question']}\n{opts}"


@torch.no_grad()
def raw_prototype_scan(
    ctrl: ShadowMoEController,
    raw_prototypes: Dict[str, Dict[int, torch.Tensor]],
    raw_question: str,
    top_k_tokens: int = 3,
    allowed_eids: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Training-free CaLLM-style raw cosine prototype router using the EXACT same
    mean-centered Base hidden states (`format_user_only`), with ZERO contrastive training.
    """
    ctrl.set_mode("base", record_shadow=False)
    for blk in ctrl.blocks.values():
        blk.capture_input = True

    prompt = format_user_only(ctrl.tokenizer, raw_question)
    inputs = ctrl.tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=256
    ).to(ctrl.device)
    ctrl.model(**inputs, use_cache=False)
    sl = min(ctrl.sys_prefix_len, inputs["input_ids"].shape[1] - 2)

    eids = allowed_eids if allowed_eids is not None else list(raw_prototypes.keys())
    scores: Dict[str, List[float]] = {eid: [] for eid in eids}
    for lidx, blk in ctrl.blocks.items():
        xc = blk.captured_x[0, sl:, :] - blk.layer_mean
        x_norm = F.normalize(xc.float(), dim=-1)  # [T, D]
        k = min(top_k_tokens, x_norm.shape[0])
        for eid in eids:
            p = raw_prototypes[eid][lidx]  # [D] normalized float32 on device
            sims = torch.matmul(x_norm, p)
            scores[eid].append(float(torch.topk(sims, k=k).values.mean().item()))
        blk.capture_input = False
        blk.captured_x = None

    return {eid: sum(v) / max(len(v), 1) for eid, v in scores.items()}


def eval_full_suite(
    ctrl: ShadowMoEController,
    squad_eps: List[Dict],
    clinc_eps: List[Dict],
    mmlu_150: List[Dict],
    gsm8k_50: List[Dict],
    method_name: str,
    router_fn=None,
    base_ood_cache: Optional[Dict[str, List[bool]]] = None,
) -> Dict:
    """
    Evaluate all 10 public continual episodes (26 SQuAD + 80 CLINC) + 200 Official OOD (150 MMLU + 50 GSM8K).
    If `base_ood_cache` is provided AND router_fn returns `None` (no expert triggered -> exact Base forward),
    we reuse the bit-for-bit identical deterministic greedy Base result while STILL running the live router
    on EVERY SINGLE ONE of the 200 OOD items! Whenever an expert IS triggered (false trigger), we run live generate().
    """
    sq_ok, sq_tot, sq_route_ok = 0, 0, 0
    cl_ok, cl_tot, cl_route_ok = 0, 0, 0
    ssd_lats: List[float] = []

    # 1. SQuAD (26 official Qs across 5 Zero-Prior passages)
    for ep in squad_eps:
        for qa in ep["qas"]:
            q = f"[{ep['title']}] {qa['question']}"
            sel, ssd_ms = router_fn(q, "squad") if router_fn else (None, 0.0)
            if ssd_ms > 0:
                ssd_lats.append(ssd_ms)
            if sel is not None:
                if sel == ep["eid"]:
                    sq_route_ok += 1
                ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            else:
                ctrl.set_mode("base")
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_SQUAD, q), max_new_tokens=36)
            sq_ok += int(squad_match(pred, qa["answers"]))
            sq_tot += 1

    # 2. CLINC150 (80 official test Qs across 5 domains / 20 intents)
    for ep in clinc_eps:
        for item in ep["test"]:
            q = item["text"]
            sel, ssd_ms = router_fn(q, "clinc") if router_fn else (None, 0.0)
            if ssd_ms > 0:
                ssd_lats.append(ssd_ms)
            if sel is not None:
                if sel == ep["eid"]:
                    cl_route_ok += 1
                ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            else:
                ctrl.set_mode("base")
            user_msg = f'Classify the intent of this user utterance: "{q}"'
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_CLINC, user_msg), max_new_tokens=12)
            cl_ok += int(clinc_match(pred, item["intent"]))
            cl_tot += 1

    # 3. 150 Official MMLU OOD
    mm_hits: List[bool] = []
    mm_false = 0
    for i, item in enumerate(mmlu_150):
        q_raw = format_mmlu_raw(item)
        sel, ssd_ms = router_fn(q_raw, "ood") if router_fn else (None, 0.0)
        if ssd_ms > 0:
            ssd_lats.append(ssd_ms)
        if sel is not None:
            mm_false += 1
            ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_MMLU, q_raw), max_new_tokens=6)
            mm_hits.append(mmlu_match(pred, item["answer_letter"]))
        elif base_ood_cache is not None:
            mm_hits.append(base_ood_cache["mmlu"][i])
        else:
            ctrl.set_mode("base")
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_MMLU, q_raw), max_new_tokens=6)
            mm_hits.append(mmlu_match(pred, item["answer_letter"]))

    # 4. 50 Official GSM8K OOD
    gs_hits: List[bool] = []
    gs_false = 0
    for i, item in enumerate(gsm8k_50):
        q_raw = item["question"]
        sel, ssd_ms = router_fn(q_raw, "ood") if router_fn else (None, 0.0)
        if ssd_ms > 0:
            ssd_lats.append(ssd_ms)
        if sel is not None:
            gs_false += 1
            ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_GSM8K, q_raw), max_new_tokens=220)
            gs_hits.append(gsm8k_match(pred, item["answer_num"]))
        elif base_ood_cache is not None:
            gs_hits.append(base_ood_cache["gsm8k"][i])
        else:
            ctrl.set_mode("base")
            pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_GSM8K, q_raw), max_new_tokens=220)
            gs_hits.append(gsm8k_match(pred, item["answer_num"]))

    mm_ok = sum(mm_hits)
    gs_ok = sum(gs_hits)
    ood_false = mm_false + gs_false
    res = {
        "method": method_name,
        "squad_acc": 100.0 * sq_ok / max(sq_tot, 1),
        "squad_correct": f"{sq_ok}/{sq_tot}",
        "squad_route_acc": 100.0 * sq_route_ok / max(sq_tot, 1) if router_fn else None,
        "clinc_acc": 100.0 * cl_ok / max(cl_tot, 1),
        "clinc_correct": f"{cl_ok}/{cl_tot}",
        "clinc_route_acc": 100.0 * cl_route_ok / max(cl_tot, 1) if router_fn else None,
        "mmlu_150_acc": 100.0 * mm_ok / len(mmlu_150),
        "mmlu_150_correct": f"{mm_ok}/{len(mmlu_150)}",
        "gsm8k_50_acc": 100.0 * gs_ok / len(gsm8k_50),
        "gsm8k_50_correct": f"{gs_ok}/{len(gsm8k_50)}",
        "ood_200_acc": 100.0 * (mm_ok + gs_ok) / (len(mmlu_150) + len(gsm8k_50)),
        "ood_false_mmlu_150": mm_false,
        "ood_false_gsm8k_50": gs_false,
        "ood_false_200": ood_false,
        "ood_false_pct": 100.0 * ood_false / (len(mmlu_150) + len(gsm8k_50)),
        "cold_ssd_ms_mean": statistics.mean(ssd_lats) if ssd_lats else 0.0,
        "cold_ssd_faults": len(ssd_lats),
        "_ood_hits": {"mmlu": mm_hits, "gsm8k": gs_hits},
    }
    print(
        f"  [{method_name:34s}] SQuAD={res['squad_acc']:5.1f}% ({res['squad_correct']}, Rt={res['squad_route_acc'] or 0:5.1f}%) | "
        f"CLINC={res['clinc_acc']:5.1f}% ({res['clinc_correct']}, Rt={res['clinc_route_acc'] or 0:5.1f}%) | "
        f"MMLU150={res['mmlu_150_acc']:5.1f}% ({res['mmlu_150_correct']}) | GSM8K50={res['gsm8k_50_acc']:5.1f}% ({res['gsm8k_50_correct']}) | "
        f"OOD_false={ood_false}/200 ({res['ood_false_pct']:4.1f}%) | SSD={res['cold_ssd_ms_mean']:.1f}ms",
        flush=True,
    )
    return res


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 84, flush=True)
    print("Workshop Reinforcement W1: 200-Item OOD + CaLLM-Bounded + Raw-Prototype vs Sleep v2", flush=True)
    print("=" * 84, flush=True)

    with open(DATA_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    with open(OOD_200_PATH, encoding="utf-8") as f:
        ood200 = json.load(f)
    with open(STEP1_RES_PATH, encoding="utf-8") as f:
        step1_res = json.load(f)

    mmlu_150 = ood200["mmlu_150"]
    gsm8k_50 = ood200["gsm8k_50"]

    # Reconstruct exact 5 SQuAD + 5 CLINC episodes matching Step 1 saved SSD experts
    cand_by_title = {c["title"]: c for c in raw["squad_candidates"]}
    squad_eps = []
    for eid, title, base_a in step1_res["selected_squad_titles"]:
        ep = dict(cand_by_title[title])
        ep["eid"] = eid
        ep["base_acc"] = base_a
        squad_eps.append(ep)
    clinc_eps = raw["clinc_domains"]
    all_eids = [ep["eid"] for ep in squad_eps] + [ep["eid"] for ep in clinc_eps]
    print(f"Loaded 10 Step-1 episodes: {all_eids}", flush=True)
    print(f"Loaded Expanded OOD: {len(mmlu_150)} MMLU (18 subjects) + {len(gsm8k_50)} GSM8K = 200 items", flush=True)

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

    ctrl = ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=list(range(28, len(model.model.layers))),
        sleep_dim=128,
        max_hot_experts=2,
    )
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_user_only)
    _, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_user_only)

    # Register all 10 existing Step-1 SSD experts into page table & build BOTH:
    # (1) Training-free raw prototypes (`raw_prototypes[eid][lidx]`)
    # (2) Contrastive + Retroactively Refreshed Shadow Router Rows (ZERO test leakage!)
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    raw_prototypes: Dict[str, Dict[int, torch.Tensor]] = {}

    for ep in squad_eps:
        eid = ep["eid"]
        p_bf16 = os.path.join(SSD_DIR, f"{eid}_bf16.safetensors")
        p_q8 = os.path.join(SSD_DIR, f"{eid}_q8.safetensors")
        assert os.path.exists(p_q8), f"Missing {p_q8}"
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ep["context"]) if len(s.strip()) > 20]
        pos_texts = [ep["title"], ep["context"]] + sents[:8]
        _, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_user_only)
        ep_pos_ctr_cache[eid] = pos_ctr
        init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}
        raw_prototypes[eid] = init_protos
        for lidx, blk in ctrl.blocks.items():
            blk.create_sleep_expert(eid, init_proto=init_protos[lidx], init_bias=0.30)
            blk.evict_hot_expert(eid)
        ctrl.page_table[eid] = ShadowPageEntry(
            eid=eid,
            domain_name=ep["title"],
            status="COLD_SSD",
            ssd_path_bf16=p_bf16,
            size_mb_bf16=os.path.getsize(p_bf16) / (1024 * 1024),
            ssd_path_q8=p_q8,
            size_mb_q8=os.path.getsize(p_q8) / (1024 * 1024),
        )

    for ep in clinc_eps:
        eid = ep["eid"]
        p_bf16 = os.path.join(SSD_DIR, f"{eid}_bf16.safetensors")
        p_q8 = os.path.join(SSD_DIR, f"{eid}_q8.safetensors")
        assert os.path.exists(p_q8), f"Missing {p_q8}"
        pos_texts = [it["text"] for it in ep["train"]]
        _, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_user_only)
        ep_pos_ctr_cache[eid] = pos_ctr
        init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}
        raw_prototypes[eid] = init_protos
        for lidx, blk in ctrl.blocks.items():
            blk.create_sleep_expert(eid, init_proto=init_protos[lidx], init_bias=0.30)
            blk.evict_hot_expert(eid)
        ctrl.page_table[eid] = ShadowPageEntry(
            eid=eid,
            domain_name=eid,
            status="COLD_SSD",
            ssd_path_bf16=p_bf16,
            size_mb_bf16=os.path.getsize(p_bf16) / (1024 * 1024),
            ssd_path_q8=p_q8,
            size_mb_q8=os.path.getsize(p_q8) / (1024 * 1024),
        )

    # Fit Contrastive + Retroactively Refreshed Shadow Router Rows (training texts + neutral buffer ONLY!)
    refresh_ms = retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=60, lr=1e-2, verbose=True)

    # Calibrate BOTH routers' thresholds strictly on Training Texts + NEGATIVE_CALIB_TEXTS (ZERO test leakage!)
    calib_pos_queries = (
        [(ep["eid"], ep["title"]) for ep in squad_eps]
        + [(ep["eid"], it["text"]) for ep in clinc_eps for it in ep["train"][:3]]
    )

    sh_pos, sh_neg = [], []
    rp_pos, rp_neg = [], []
    for eid, txt in calib_pos_queries:
        sc_sh, _ = ctrl.prefill_shadow_scan(txt, format_user_only, top_k_tokens=3)
        sh_pos.append(sc_sh[eid])
        sc_rp = raw_prototype_scan(ctrl, raw_prototypes, txt, top_k_tokens=3)
        rp_pos.append(sc_rp[eid])
    for nt in NEGATIVE_CALIB_TEXTS:
        sc_sh, _ = ctrl.prefill_shadow_scan(nt, format_user_only, top_k_tokens=3)
        sh_neg.append(max(sc_sh.values()))
        sc_rp = raw_prototype_scan(ctrl, raw_prototypes, nt, top_k_tokens=3)
        rp_neg.append(max(sc_rp.values()))

    shadow_thresh = max(0.25, min(0.55, 0.5 * (max(sh_neg) + statistics.mean(sh_pos))))
    raw_proto_thresh = 0.5 * (max(rp_neg) + statistics.mean(rp_pos))
    print(
        f"  [Calib Shadow-Row] pos_mean={statistics.mean(sh_pos):.3f}, neg_max={max(sh_neg):.3f} -> thresh={shadow_thresh:.3f}\n"
        f"  [Calib Raw-Proto ] pos_mean={statistics.mean(rp_pos):.3f}, neg_max={max(rp_neg):.3f} -> thresh={raw_proto_thresh:.3f}",
        flush=True,
    )

    # Build External TF-IDF Index (LoRARetriever) + calibrate strict TF-IDF threshold on NEGATIVE_CALIB_TEXTS
    ep_docs = [f"{ep['title']} {ep['context']}" for ep in squad_eps] + [
        " ".join(it["text"] for it in ep["train"]) for ep in clinc_eps
    ]
    lr_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    lr_mat = lr_vec.fit_transform(ep_docs)
    lr_neg_max = max(float((lr_mat @ lr_vec.transform([nt]).T).toarray().ravel().max()) for nt in NEGATIVE_CALIB_TEXTS)
    lr_pos_mean = statistics.mean(
        float((lr_mat @ lr_vec.transform([txt]).T).toarray().ravel()[all_eids.index(eid)])
        for eid, txt in calib_pos_queries
    )
    lr_strict_thresh = max(0.08, 0.5 * (lr_neg_max + lr_pos_mean))
    print(
        f"  [Calib LoRARetriever TF-IDF] pos_mean={lr_pos_mean:.3f}, neg_max={lr_neg_max:.3f} -> strict_thresh={lr_strict_thresh:.3f}",
        flush=True,
    )

    results = {
        "ood_counts": {"mmlu": len(mmlu_150), "gsm8k": len(gsm8k_50), "total": len(mmlu_150) + len(gsm8k_50)},
        "calibration": {
            "shadow_thresh": shadow_thresh,
            "shadow_pos_mean": statistics.mean(sh_pos),
            "shadow_neg_max": max(sh_neg),
            "raw_proto_thresh": raw_proto_thresh,
            "raw_proto_pos_mean": statistics.mean(rp_pos),
            "raw_proto_neg_max": max(rp_neg),
            "tfidf_default_thresh": 0.06,
            "tfidf_strict_thresh": lr_strict_thresh,
            "refresh_ms_10eps": refresh_ms,
        },
        "methods": {},
    }

    # --- [1] Base Qwen3-30B-A3B (BF16) on full 106 tasks + 200 OOD ---
    print("\n--- [1] Base Qwen3-30B-A3B (Zero-Shot, 200 Official OOD) ---", flush=True)
    base_res = eval_full_suite(ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50, "Base (BF16)", router_fn=None)
    base_ood_cache = base_res.pop("_ood_hits")
    results["methods"]["base_bf16"] = base_res

    # --- [2] CaLLM-Bounded-Overwrite (cap=2, NO SSD -> only last 2 episodes survive in 120MB VRAM!) ---
    print("\n--- [2] CaLLM-Style Bounded Overwrite (cap=2, NO SSD; only last 2 slots survive) ---", flush=True)
    surviving_2 = all_eids[-2:]  # ['clinc_auto', 'clinc_dining'] after sequential arrival of 1..10
    ctrl.ensure_experts_hot(surviving_2, use_q8_file=True)

    # 2A: CaLLM-Bounded with Raw-Prototype routing among surviving 2 slots
    def callm_bounded_proto_router(q: str, track: str):
        sc = raw_prototype_scan(ctrl, raw_prototypes, q, top_k_tokens=3, allowed_eids=surviving_2)
        best_eid, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= raw_proto_thresh:
            return best_eid, 0.0
        return None, 0.0

    r_callm_proto = eval_full_suite(
        ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
        "CaLLM-Bounded (cap=2, No SSD, Proto)", router_fn=callm_bounded_proto_router, base_ood_cache=base_ood_cache
    )
    r_callm_proto.pop("_ood_hits")
    results["methods"]["callm_bounded_no_ssd_proto"] = r_callm_proto

    # 2B: CaLLM-Bounded Oracle-Gated Upper Bound (zero misrouting on overwritten episodes -> falls back cleanly to Base)
    def callm_bounded_oracle_router(q: str, track: str):
        sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
        sub = {e: sc[e] for e in surviving_2}
        best_eid, best_s = max(sub.items(), key=lambda x: x[1])
        if best_s >= shadow_thresh:
            return best_eid, 0.0
        return None, 0.0

    r_callm_upper = eval_full_suite(
        ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
        "CaLLM-Bounded (cap=2, No SSD, Shadow)", router_fn=callm_bounded_oracle_router, base_ood_cache=base_ood_cache
    )
    r_callm_upper.pop("_ood_hits")
    results["methods"]["callm_bounded_no_ssd_shadow"] = r_callm_upper

    # --- [3] Training-Free Raw-Prototype Router + NVMe SSD (isolates Contrastive Shadow-Row Refresh!) ---
    print("\n--- [3] Training-Free Raw-Prototype Router + Q8 SSD (max_hot=2/10) ---", flush=True)
    ctrl.ensure_experts_hot(surviving_2, use_q8_file=True)

    def raw_proto_ssd_router(q: str, track: str):
        sc = raw_prototype_scan(ctrl, raw_prototypes, q, top_k_tokens=3)
        best_eid, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= raw_proto_thresh:
            _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            return best_eid, (lats[0] if lats else 0.0)
        return None, 0.0

    r_raw_proto = eval_full_suite(
        ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
        "Raw-Prototype (Training-Free) + SSD", router_fn=raw_proto_ssd_router, base_ood_cache=base_ood_cache
    )
    r_raw_proto.pop("_ood_hits")
    results["methods"]["raw_prototype_ssd"] = r_raw_proto

    # --- [4] LoRARetriever (External TF-IDF + Q8 SSD) at BOTH default (0.06) and strict calibrated threshold ---
    print("\n--- [4] LoRARetriever (External TF-IDF + Q8 SSD, default=0.06 & strict calibrated) ---", flush=True)
    for tag, th in (("default_0.06", 0.06), ("strict_calib", lr_strict_thresh)):
        ctrl.ensure_experts_hot(surviving_2, use_q8_file=True)

        def make_lr_router(threshold):
            def _fn(q: str, track: str):
                sims = (lr_mat @ lr_vec.transform([q]).T).toarray().ravel()
                bi = int(np.argmax(sims))
                if float(sims[bi]) >= threshold:
                    eid = all_eids[bi]
                    _, _, lats = ctrl.ensure_experts_hot([eid], use_q8_file=True)
                    return eid, (lats[0] if lats else 0.0)
                return None, 0.0
            return _fn

        r_lr = eval_full_suite(
            ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
            f"LoRARetriever ({tag}={th:.2f})", router_fn=make_lr_router(th), base_ood_cache=base_ood_cache
        )
        r_lr.pop("_ood_hits")
        results["methods"][f"loraretriever_{tag}"] = r_lr

    # --- [5] OURS: Shadow-Row Sleep v2 (BF16 Base + Q8 SSD 15.1MB, max_hot=2/10) ---
    print("\n--- [5] OURS: Shadow-Row Sleep v2 (BF16 Base + Q8 SSD, 200 Official OOD) ---", flush=True)
    ctrl.ensure_experts_hot(surviving_2, use_q8_file=True)

    def shadow_v2_router(q: str, track: str):
        sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
        best_eid, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= shadow_thresh:
            _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            return best_eid, (lats[0] if lats else 0.0)
        return None, 0.0

    r_ours_bf16 = eval_full_suite(
        ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
        "Sleep v2 (BF16 Base + Q8 SSD)", router_fn=shadow_v2_router, base_ood_cache=base_ood_cache
    )
    r_ours_bf16.pop("_ood_hits")
    results["methods"]["sleep_v2_bf16_base"] = r_ours_bf16

    # --- [6] OURS: Shadow-Row Sleep v2 (Weight-Only Q8 INT8 Base ~29.8GB + Q8 SSD) — FRESH 200 OOD! ---
    print("\n--- [6] OURS: Shadow-Row Sleep v2 (Q8 INT8 Base + Q8 SSD — ALL 200 OOD FRESH!) ---", flush=True)
    alloc_before = torch.cuda.memory_allocated() / (1024 ** 3)
    ctrl.quantize_base_to_int8()
    alloc_after = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"  Torch Alloc: {alloc_before:.2f}GB -> {alloc_after:.2f}GB (saved {alloc_before-alloc_after:.2f}GB)", flush=True)
    results["q8_base_alloc_gb"] = {"before": alloc_before, "after": alloc_after, "saved": alloc_before - alloc_after}

    ctrl.ensure_experts_hot(surviving_2, use_q8_file=True)
    r_ours_q8 = eval_full_suite(
        ctrl, squad_eps, clinc_eps, mmlu_150, gsm8k_50,
        "Sleep v2 (Q8 Base + Q8 SSD)", router_fn=shadow_v2_router, base_ood_cache=None  # ALL 200 OOD LIVE on Q8!
    )
    r_ours_q8.pop("_ood_hits")
    results["methods"]["sleep_v2_q8_base"] = r_ours_q8

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nWORKSHOP W1 COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
