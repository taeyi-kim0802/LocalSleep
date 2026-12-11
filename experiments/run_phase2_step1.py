"""
Phase 2 Step 1: Official Public Benchmarks Head-to-Head on Qwen3-30B-A3B-Instruct-2507.

Benchmarks (10 Continual Episodes, max_hot_experts=2 -> 80% evicted to NVMe SSD!):
  Track 1 — Factual Document Incorporation: 5 Zero-Prior Official `rajpurkar/squad` passages
            (Wake uses ONLY the passage + Base-model self-generated study QAs; zero official test Qs leaked!)
  Track 2 — Procedural Classification Skill:  5 Official `clinc/clinc_oos` domains x 4 intents = 20 classes (80 test Qs)
  Track 3 — Official OOD General Retention: 30 `cais/mmlu` + 20 `openai/gsm8k` = 50 official OOD items

Methods Compared Apples-to-Apples:
  1. Base Qwen3-30B-A3B (Zero-Shot)
  2. Sequential Shared SwiGLU SFT (Single shared expert across all 10 episodes — Catastrophic Forgetting baseline)
  3. RAG (TF-IDF/BM25 retrieval injected into prompt context — measures accuracy, extra prompt tokens & latency!)
  4. LoRARetriever (External TF-IDF retriever + same 10 SSD experts, max_hot=2 — isolates In-Model Shadow Router!)
  5. Shadow-Row Native MoE Sleep v2 (BF16 Base + Q8 SSD 15.1MB, max_hot=2/10, ZERO external retriever!)
  6. Shadow-Row Native MoE Sleep v2 (Weight-Only Q8 Base ~29.9GB + Q8 SSD 15.1MB, max_hot=2/10)
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO_ROOT, 'src'), os.path.join(_REPO_ROOT, 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_WORK_DIR = os.environ.get('SLEEP_MOE_WORKDIR', _REPO_ROOT)

import json
import math
import os
import random
import re
import statistics
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset import NEGATIVE_CALIB_TEXTS
from moe_sleep_engine import (
    _batch_distill_kl,
    _generate_ids,
    prepare_masked_batch,
    token_levenshtein,
)
from moe_sleep_engine_v2 import (
    _ffn_null_space_loss,
    extract_raw_and_centered_tokens,
    retroactive_shadow_refresh,
)
from run_moe_experiment import get_gtt_gb
from shadow_moe import ShadowMoEController

MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
DATA_PATH = os.path.join(_WORK_DIR, "public_data_raw.json")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase2_step1")
RESULT_PATH = os.path.join(_WORK_DIR, "results_phase2_step1.json")


# =============================================================================
# Unified Prompt Formatters
# =============================================================================

def format_user_only(tokenizer, text: str) -> str:
    """
    Uniform, task-agnostic user-only template used EXCLUSIVELY for Shadow-Row Prefill Scan
    and layer-mean centering so SQuAD, CLINC150, MMLU, and GSM8K share the EXACT same prefix
    and the Shadow Router cannot cheat using system-prompt differences!
    """
    messages = [{"role": "user", "content": text}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_chat(tokenizer, system_msg: str, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


SYS_SQUAD = "You are a precise factual assistant. Answer the question concisely in one short sentence."
SYS_CLINC = (
    "You are an intent classifier. Output ONLY the exact canonical snake_case intent label "
    "(e.g., freeze_account, book_flight, oil_change_when) with no explanation."
)
SYS_MMLU = "You are an academic exam assistant. Reply with ONLY the single capital letter (A, B, C, or D)."
SYS_GSM8K = "Solve the math word problem concisely step by step, and end with 'Final Answer: <number>'."


# =============================================================================
# Metric Helpers
# =============================================================================

def norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def squad_match(pred: str, gold_answers: List[str]) -> bool:
    pn = norm_text(pred)
    for g in gold_answers:
        gn = norm_text(g)
        if gn and (gn in pn or pn in gn):
            return True
    return False


def clinc_match(pred: str, gold_intent: str) -> bool:
    p = pred.strip().lower()
    # Extract first snake_case token
    toks = re.findall(r"[a-z0-9_]+", p)
    if not toks:
        return False
    return toks[0] == gold_intent.lower() or gold_intent.lower() in toks[:2]


def mmlu_match(pred: str, gold_letter: str) -> bool:
    m = re.search(r"\b([ABCD])\b", pred.strip().upper())
    return (m.group(1) == gold_letter.upper()) if m else False


def gsm8k_match(pred: str, gold_num: str) -> bool:
    p = pred.replace(",", "")
    m = re.search(r"final\s*answer\s*[:\-]?\s*\$?\s*(-?\d+(?:\.\d+)?)", p, re.I)
    if m:
        val = m.group(1)
    else:
        nums = re.findall(r"-?\d+(?:\.\d+)?", p)
        val = nums[-1] if nums else ""
    try:
        return abs(float(val) - float(gold_num)) < 1e-3
    except Exception:
        return False


def timed_generate(ctrl: ShadowMoEController, prompt_str: str, max_new_tokens: int) -> Tuple[str, int, float]:
    inputs = ctrl.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(ctrl.device)
    n_prompt_toks = int(inputs["input_ids"].shape[1])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = ctrl.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=ctrl.tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    text = ctrl.tokenizer.decode(out[0][n_prompt_toks:], skip_special_tokens=True).strip()
    return text, n_prompt_toks, lat_ms


# =============================================================================
# Self-Study QA Generator for SQuAD (Zero Official Test Question Leakage!)
# =============================================================================

@torch.no_grad()
def self_study_generate_squad_qas(ctrl: ShadowMoEController, title: str, context: str) -> List[Tuple[str, str]]:
    """
    SEAL / Sleep-style Self-Study:
    Frozen Base reads ONLY the raw SQuAD passage (`context`) and synthesizes 6 factual Q&A pairs
    mentioning the article topic (`title`) so the consolidated knowledge is retrievable without context!
    """
    ctrl.set_mode("base")
    prompt = format_chat(
        ctrl.tokenizer,
        "You are a study-guide creator. Generate exactly 6 concise, self-contained factual Q&A pairs covering every key fact, name, date, and number in the passage. Each question MUST explicitly mention the topic name so it makes sense without the passage. Format strictly as:\nQ1: ...\nA1: ...\n...\nQ6: ...\nA6: ...",
        f"Topic: {title}\nPassage:\n{context}\n\nGenerate 6 self-contained Q&A pairs:",
    )
    raw, _, _ = timed_generate(ctrl, prompt, max_new_tokens=420)
    qas = []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    cur_q = None
    for ln in lines:
        clean_ln = re.sub(r"^[\*\-\#\s]+", "", ln)
        mq = re.match(r"^Q\d*\s*[:\.\)]\s*(.+)$", clean_ln, re.I)
        ma = re.match(r"^A\d*\s*[:\.\)]\s*(.+)$", clean_ln, re.I)
        if mq:
            cur_q = re.sub(r"\*+", "", mq.group(1)).strip()
        elif ma and cur_q:
            qas.append((cur_q, re.sub(r"\*+", "", ma.group(1)).strip()))
            cur_q = None
    return qas[:6]


# =============================================================================
# Fast Streamlined Wake + Sleep v2 Consolidation (Optimized ~2.5 min/episode)
# =============================================================================

def wake_train_pairs(
    ctrl: ShadowMoEController,
    train_pairs: List[Tuple[str, str]],
    eid: str,
    steps: int = 20,
    lr: float = 5e-4,
    reset_first: bool = True,
    verbose: bool = True,
) -> float:
    t0 = time.perf_counter()
    if reset_first:
        ctrl.reset_wake_memory()
    ctrl.set_mode("wake_fast")
    ctrl.set_trainable_wake()
    opt = torch.optim.AdamW(ctrl.wake_parameters(), lr=lr, weight_decay=0.01)

    # Mini-batch if >10 pairs (e.g. CLINC has 24 utterances -> 2 mini-batches of 12 for crisp GPU utilization)
    bsz = 12
    for step in range(steps):
        opt.zero_grad()
        random.shuffle(train_pairs)
        chunks = [train_pairs[i : i + bsz] for i in range(0, len(train_pairs), bsz)]
        tot_loss = 0.0
        for ch in chunks:
            ids, mask, lbl = prepare_masked_batch(ctrl.tokenizer, ch, ctrl.device)
            loss = ctrl.model(input_ids=ids, attention_mask=mask, labels=lbl, use_cache=False).loss
            (loss / len(chunks)).backward()
            tot_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(ctrl.wake_parameters(), 1.0)
        opt.step()
        if verbose and (step == 0 or step == steps - 1):
            print(f"    [Wake:{eid}] step {step+1:02d}/{steps} | loss={tot_loss/len(chunks):.4f}", flush=True)
    return time.perf_counter() - t0


def sleep_consolidate_fast_v2(
    ctrl: ShadowMoEController,
    eid: str,
    domain_name: str,
    replay_prompts: List[str],
    pos_index_texts: List[str],
    neg_raw_tokens: Dict[int, torch.Tensor],
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]],
    base_neg_ctr: Dict[int, torch.Tensor],
    steps: int = 18,
    lr_ffn: float = 5e-4,
    null_space_weight: float = 8.0,
    max_replay_toks: int = 44,
    verbose: bool = True,
) -> Dict:
    t0 = time.perf_counter()

    # 1. Extract positive tokens using uniform task-agnostic user template
    pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_index_texts, format_user_only)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}

    # 2. Teacher (`wake_fast`) generates self-replay dataset D_T (zero ground-truth labels!)
    ctrl.set_mode("wake_fast")
    teacher_dreams = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=max_replay_toks, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))
    teacher_seqs_all = [(full_ids, p_len) for _, full_ids, p_len in teacher_dreams]

    # 3. Allocate fresh SwiGLU Sleep Expert (decoupled canonical 1.0 scale!)
    ctrl.allocate_sleep_expert(eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(eid, include_router=False)
    opt = torch.optim.AdamW(ffn_params, lr=lr_ffn, weight_decay=0.01)

    ema_r = 0.5
    pos_rms, neg_rms = 0.0, 0.0
    for step in range(steps):
        opt.zero_grad()
        # (a) Off-policy GKD (chunked at 10 for memory efficiency)
        sub_off = teacher_seqs_all if len(teacher_seqs_all) <= 10 else random.sample(teacher_seqs_all, 10)
        loss_off = _batch_distill_kl(ctrl, sub_off, eid, mode_kl="forward", temperature=1.5, use_gate_in_train=False)
        (0.60 * loss_off).backward()
        off_v = float(loss_off.item())

        # (b) On-policy Student rollout GKD (every 2nd step after step 1)
        on_v = 0.0
        if step >= 2 and step % 2 == 0:
            p_ids, _, p_len = teacher_dreams[(step // 2) % len(teacher_dreams)]
            ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            with torch.no_grad():
                s_full = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=min(32, max_replay_toks), do_sample=True, temperature=0.7)
            loss_on = _batch_distill_kl(ctrl, [(s_full, p_len)], eid, mode_kl="reverse", temperature=1.5, use_gate_in_train=False)
            (0.25 * loss_on).backward()
            on_v = float(loss_on.item())

        # (c) RL Learning-to-Imitate (LTI, every 3rd step after step 2)
        step_r = 0.0
        if step >= 3 and step % 3 == 0:
            p_ids, t_full, p_len = random.choice(teacher_dreams)
            t_resp = t_full[0, p_len:]
            if t_resp.numel() >= 3:
                cut = random.randint(1, max(1, t_resp.numel() // 2))
                pref = t_full[:, : p_len + cut]
                t_suf = t_resp[cut:].tolist()
                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                with torch.no_grad():
                    s_cont = _generate_ids(ctrl.model, ctrl.tokenizer, pref, max_new_tokens=min(24, len(t_suf) + 5), do_sample=True, temperature=0.7)
                s_suf = s_cont[0, pref.shape[1] :].tolist()
                dist = token_levenshtein(s_suf, t_suf)
                denom = max(len(s_suf), len(t_suf), 1)
                r_abs = (1.0 - dist / denom) if dist <= int(0.85 * denom) else 0.0
                t_set = set(ctrl.tokenizer.decode(t_suf, skip_special_tokens=True).lower().split())
                s_set = set(ctrl.tokenizer.decode(s_suf, skip_special_tokens=True).lower().split())
                r_sem = (len(t_set & s_set) / max(len(t_set | s_set), 1)) if (t_set or s_set) else 0.0
                r = 0.5 * r_sem + 0.5 * r_abs
                adv = r - ema_r
                ema_r = 0.85 * ema_r + 0.15 * r
                step_r = r
                if s_cont.shape[1] > pref.shape[1] + 1 and abs(adv) > 1e-4:
                    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                    s_log = ctrl.model(input_ids=s_cont, use_cache=False).logits[:, pref.shape[1] - 1 : -1, :].float()
                    tok_lp = F.log_softmax(s_log, dim=-1).gather(-1, s_cont[:, pref.shape[1] :].unsqueeze(-1)).squeeze(-1).mean()
                    (0.15 * (-(max(-0.5, min(0.5, adv))) * tok_lp)).backward()

        # (d) FFN Null-Space Orthogonality Loss (<0.5ms!)
        null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
        (null_space_weight * null_loss).backward()

        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        opt.step()
        if verbose and (step == 0 or step == steps - 1):
            print(
                f"    [Sleep-v2:{eid}] step {step+1:02d}/{steps} | off={off_v:.4f} on={on_v:.4f} "
                f"lti={step_r:.2f} | FFN_sel={pos_rms/max(neg_rms,1e-6):.2f}x",
                flush=True,
            )

    # 4. Lightweight REM Dreaming (2 dreams with random expert blend + Teacher-KL + Null-Space refine)
    other_hot = [e for e in ctrl.hot_eids if e != eid and e in ctrl.page_table]
    dreams = []
    with torch.no_grad():
        for p_str in replay_prompts[:2]:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            if other_hot:
                ctrl.set_mode("dream_blend", blend_weights={eid: 1.0, random.choice(other_hot): 0.15})
            else:
                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            d_full = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=min(36, max_replay_toks), do_sample=True, temperature=0.8)
            dreams.append((d_full, p_ids.shape[1]))
    for _ in range(2):
        opt.zero_grad()
        d_loss = _batch_distill_kl(ctrl, dreams, eid, mode_kl="jsd", temperature=1.5, use_gate_in_train=False)
        null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
        (d_loss + null_space_weight * null_loss).backward()
        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        opt.step()

    # 5. Synaptic Pruning + Persist to SSD (BF16 & Q8) + Evict Coldest Hot Expert
    ctrl.reset_wake_memory()
    evicted = ctrl.register_and_enforce_cap(eid, domain_name)

    # 6. Automatic Retroactive Shadow-Row Refresh across ALL 1..k episodes!
    ep_pos_ctr_cache[eid] = pos_ctr
    refresh_ms = retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=55, lr=1e-2, verbose=False)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"    [Sleep-Done:{eid}] {elapsed:.1f}s (refresh {refresh_ms:.0f}ms) | "
            f"Hot={ctrl.hot_eids} | Evicted={evicted} | Sel={pos_rms/max(neg_rms,1e-6):.2f}x | GTT={get_gtt_gb():.2f}GB",
            flush=True,
        )
    return {"sleep_s": elapsed, "refresh_ms": refresh_ms, "pos_raw": pos_raw, "pos_ctr": pos_ctr, "evicted": evicted}


# =============================================================================
# Evaluators for All 6 Methods
# =============================================================================

def eval_all_tracks(
    ctrl: ShadowMoEController,
    squad_eps: List[Dict],
    clinc_eps: List[Dict],
    mmlu_items: List[Dict],
    gsm8k_items: List[Dict],
    method_name: str,
    router_fn=None,       # returns (selected_eid_or_None, extra_prompt_ctx_or_None, ssd_lat_ms)
    fixed_mode: str = "base",
) -> Dict:
    """Unified evaluator across SQuAD (25+ Qs), CLINC150 (80 Qs), MMLU (30 Qs), and GSM8K (20 Qs)."""
    sq_ok, sq_tot, sq_route_ok = 0, 0, 0
    cl_ok, cl_tot, cl_route_ok = 0, 0, 0
    mm_ok, gs_ok = 0, 0
    ood_false = 0
    prompt_toks_sq, prompt_toks_cl = [], []
    lats_sq, lats_cl, ssd_lats = [], [], []

    # 1. SQuAD (Zero-Prior Official Held-Out Qs)
    for ep in squad_eps:
        for qa in ep["qas"]:
            q = f"[{ep['title']}] {qa['question']}"
            sel, rag_ctx, ssd_ms = router_fn(q, "squad") if router_fn else (None, None, 0.0)
            if ssd_ms > 0:
                ssd_lats.append(ssd_ms)
            if sel == ep["eid"]:
                sq_route_ok += 1
            if sel is not None:
                ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            else:
                ctrl.set_mode(fixed_mode)
            user_msg = f"Context:\n{rag_ctx}\n\nQuestion: {q}" if rag_ctx else q
            pred, ntok, lat = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_SQUAD, user_msg), max_new_tokens=36)
            prompt_toks_sq.append(ntok)
            lats_sq.append(lat + ssd_ms)
            sq_ok += int(squad_match(pred, qa["answers"]))
            sq_tot += 1

    # 2. CLINC150 (80 Official Held-Out Test Utterances across 5 domains / 20 intents)
    for ep in clinc_eps:
        for item in ep["test"]:
            q = item["text"]
            sel, rag_ctx, ssd_ms = router_fn(q, "clinc") if router_fn else (None, None, 0.0)
            if ssd_ms > 0:
                ssd_lats.append(ssd_ms)
            if sel == ep["eid"]:
                cl_route_ok += 1
            if sel is not None:
                ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
            else:
                ctrl.set_mode(fixed_mode)
            if rag_ctx:
                user_msg = f"Examples:\n{rag_ctx}\n\nClassify the intent of this user utterance: \"{q}\""
            else:
                user_msg = f"Classify the intent of this user utterance: \"{q}\""
            pred, ntok, lat = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_CLINC, user_msg), max_new_tokens=12)
            prompt_toks_cl.append(ntok)
            lats_cl.append(lat + ssd_ms)
            cl_ok += int(clinc_match(pred, item["intent"]))
            cl_tot += 1

    # 3. MMLU (30 Official Test Qs)
    letters = ["A", "B", "C", "D"]
    for item in mmlu_items:
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
        q_raw = f"{item['question']}\n{opts}"
        sel, _, ssd_ms = router_fn(q_raw, "ood") if router_fn else (None, None, 0.0)
        if sel is not None:
            ood_false += 1
            ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
        else:
            ctrl.set_mode(fixed_mode)
        pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_MMLU, q_raw), max_new_tokens=6)
        mm_ok += int(mmlu_match(pred, item["answer_letter"]))

    # 4. GSM8K (20 Official Math Word Problems)
    for item in gsm8k_items:
        q_raw = item["question"]
        sel, _, ssd_ms = router_fn(q_raw, "ood") if router_fn else (None, None, 0.0)
        if sel is not None:
            ood_false += 1
            ctrl.set_mode("dream_blend", blend_weights={sel: 1.0})
        else:
            ctrl.set_mode(fixed_mode)
        pred, _, _ = timed_generate(ctrl, format_chat(ctrl.tokenizer, SYS_GSM8K, q_raw), max_new_tokens=220)
        gs_ok += int(gsm8k_match(pred, item["answer_num"]))

    res = {
        "squad_acc": 100.0 * sq_ok / max(sq_tot, 1),
        "squad_correct": f"{sq_ok}/{sq_tot}",
        "squad_route_acc": 100.0 * sq_route_ok / max(sq_tot, 1) if router_fn else None,
        "clinc_acc": 100.0 * cl_ok / max(cl_tot, 1),
        "clinc_correct": f"{cl_ok}/{cl_tot}",
        "clinc_route_acc": 100.0 * cl_route_ok / max(cl_tot, 1) if router_fn else None,
        "mmlu_acc": 100.0 * mm_ok / len(mmlu_items),
        "gsm8k_acc": 100.0 * gs_ok / len(gsm8k_items),
        "ood_avg": 100.0 * (mm_ok + gs_ok) / (len(mmlu_items) + len(gsm8k_items)),
        "ood_false_triggers_50": ood_false,
        "avg_prompt_toks_squad": statistics.mean(prompt_toks_sq),
        "avg_prompt_toks_clinc": statistics.mean(prompt_toks_cl),
        "avg_lat_ms_squad": statistics.mean(lats_sq),
        "avg_lat_ms_clinc": statistics.mean(lats_cl),
        "cold_ssd_ms_mean": statistics.mean(ssd_lats) if ssd_lats else 0.0,
        "cold_ssd_faults": len(ssd_lats),
    }
    print(
        f"  [{method_name:24s}] SQuAD={res['squad_acc']:5.1f}% ({res['squad_correct']}) | "
        f"CLINC={res['clinc_acc']:5.1f}% ({res['clinc_correct']}) | "
        f"MMLU={res['mmlu_acc']:5.1f}% | GSM8K={res['gsm8k_acc']:5.1f}% | "
        f"OOD_false={ood_false}/50 | Toks(SQ/CL)={res['avg_prompt_toks_squad']:.0f}/{res['avg_prompt_toks_clinc']:.0f} | "
        f"SSD={res['cold_ssd_ms_mean']:.1f}ms ({res['cold_ssd_faults']} faults)",
        flush=True,
    )
    return res


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 80, flush=True)
    print("Phase 2 Step 1: Official Public Benchmarks (SQuAD + CLINC150 + MMLU + GSM8K)", flush=True)
    print("6 Methods: Base | Seq-SFT | RAG | LoRARetriever | Sleep-v2 (BF16) | Sleep-v2 (Q8)", flush=True)
    print("=" * 80, flush=True)

    with open(DATA_PATH, encoding="utf-8") as f:
        raw = json.load(f)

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
        max_hot_experts=2,  # Strict cap: 2 Hot out of 10 continual episodes (80% evicted to NVMe SSD!)
    )
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_user_only)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_user_only)

    # =========================================================================
    # 0. Zero-Prior SQuAD Filtering (pick 5 passages where Base scores LOWEST!)
    # =========================================================================
    print("\n--- [0] Zero-Prior SQuAD Passage Selection on Base Qwen3-30B-A3B ---", flush=True)
    ctrl.set_mode("base")
    scored_sq = []
    for cand in raw["squad_candidates"]:
        hits = 0
        for qa in cand["qas"]:
            q = f"[{cand['title']}] {qa['question']}"
            pred, _, _ = timed_generate(ctrl, format_chat(tokenizer, SYS_SQUAD, q), max_new_tokens=32)
            hits += int(squad_match(pred, qa["answers"]))
        acc = 100.0 * hits / len(cand["qas"])
        scored_sq.append((acc, cand))
        print(f"  Candidate '{cand['title'][:32]:32s}': Base={acc:5.1f}% ({hits}/{len(cand['qas'])})", flush=True)

    scored_sq.sort(key=lambda x: x[0])
    squad_eps = []
    for idx, (base_a, cand) in enumerate(scored_sq[:5], 1):
        ep = dict(cand)
        ep["eid"] = f"sq{idx}_{re.sub(r'[^a-z0-9]+', '_', cand['title'].lower()).strip('_')[:14]}"
        ep["base_acc"] = base_a
        # Self-study QA generation from passage ONLY (zero test Qs used!)
        ep["study_qas"] = self_study_generate_squad_qas(ctrl, cand["title"], cand["context"])
        squad_eps.append(ep)
        print(f"  -> Selected {ep['eid']} (Base={base_a:.1f}%, self-generated {len(ep['study_qas'])} study QAs)", flush=True)

    clinc_eps = raw["clinc_domains"]
    mmlu_items = raw["mmlu"]
    gsm8k_items = raw["gsm8k"]

    results = {
        "selected_squad_titles": [(e["eid"], e["title"], e["base_acc"]) for e in squad_eps],
        "clinc_domains": [(e["eid"], e["intents"]) for e in clinc_eps],
        "max_hot_experts": 2,
        "total_episodes": 10,
    }

    # =========================================================================
    # METHOD 1: Base Qwen3-30B-A3B (Zero-Shot)
    # =========================================================================
    print("\n--- [Method 1] Base Qwen3-30B-A3B (Zero-Shot) ---", flush=True)
    results["base"] = eval_all_tracks(ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items, "Base (Zero-Shot)", fixed_mode="base")

    # =========================================================================
    # METHOD 2: RAG Baseline (TF-IDF Retrieval In-Context — SQuAD passages + CLINC few-shot bank)
    # =========================================================================
    print("\n--- [Method 2] RAG Baseline (In-Context Retrieval) ---", flush=True)
    sq_corpus = [f"{ep['title']}\n{ep['context']}" for ep in squad_eps]
    sq_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    sq_mat = sq_vec.fit_transform(sq_corpus)

    cl_train_all = [(it["text"], it["intent"]) for ep in clinc_eps for it in ep["train"]]
    cl_vec = TfidfVectorizer(ngram_range=(1, 2))
    cl_mat = cl_vec.fit_transform([t for t, _ in cl_train_all])

    def rag_router(q: str, track: str):
        if track == "squad":
            sims = (sq_mat @ sq_vec.transform([q]).T).toarray().ravel()
            top2 = np.argsort(-sims)[:2]
            ctx = "\n\n".join(sq_corpus[i] for i in top2)
            return None, ctx, 0.0
        elif track == "clinc":
            sims = (cl_mat @ cl_vec.transform([q]).T).toarray().ravel()
            top8 = np.argsort(-sims)[:8]
            ctx = "\n".join(f'Utterance: "{cl_train_all[i][0]}" -> Intent: {cl_train_all[i][1]}' for i in top8)
            return None, ctx, 0.0
        else:
            return None, None, 0.0

    results["rag"] = eval_all_tracks(ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items, "RAG (In-Context)", router_fn=rag_router, fixed_mode="base")

    # =========================================================================
    # METHOD 3: Sequential Shared SwiGLU SFT (10 Episodes sequentially — CF Baseline)
    # =========================================================================
    print("\n--- [Method 3] Sequential Shared SwiGLU SFT (10 Episodes, No Sleep) ---", flush=True)
    ctrl.reset_wake_memory()
    for ep in squad_eps:
        p_pass = format_chat(tokenizer, SYS_SQUAD, f"Summarize key facts about {ep['title']}.")
        pairs = [(p_pass, p_pass + ep["context"] + tokenizer.eos_token)]
        for sq, sa in ep["study_qas"]:
            p_q = format_chat(tokenizer, SYS_SQUAD, sq)
            pairs.append((p_q, p_q + sa + tokenizer.eos_token))
        wake_train_pairs(ctrl, pairs, ep["eid"], steps=18, lr=5e-4, reset_first=False, verbose=False)
    for ep in clinc_eps:
        pairs = []
        for it in ep["train"]:
            p_q = format_chat(tokenizer, SYS_CLINC, f"Classify the intent of this user utterance: \"{it['text']}\"")
            pairs.append((p_q, p_q + it["intent"] + tokenizer.eos_token))
        wake_train_pairs(ctrl, pairs, ep["eid"], steps=18, lr=5e-4, reset_first=False, verbose=False)

    results["sequential_sft"] = eval_all_tracks(ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items, "Sequential Shared SFT", fixed_mode="wake_fast")
    ctrl.reset_wake_memory()

    # =========================================================================
    # TRAIN 10 CONTINUAL EPISODES WITH SHADOW-ROW NATIVE MoE SLEEP v2 (max_hot=2/10!)
    # =========================================================================
    print("\n--- [Training] Shadow-Row Native MoE Sleep v2 across 10 Episodes (max_hot=2/10) ---", flush=True)
    running_neg_raw = {lidx: t.clone() for lidx, t in base_neg_raw.items()}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    lifecycle = []

    # Episodes 1..5: Zero-Prior SQuAD (Self-Study from Passage ONLY!)
    for ep in squad_eps:
        print(f"\n  >>> [SQuAD Episode] {ep['eid']} ({ep['title']}) <<<", flush=True)
        p_pass = format_chat(tokenizer, SYS_SQUAD, f"Summarize key facts about {ep['title']}.")
        pairs = [(p_pass, p_pass + ep["context"] + tokenizer.eos_token)]
        for sq, sa in ep["study_qas"]:
            p_q = format_chat(tokenizer, SYS_SQUAD, sq)
            pairs.append((p_q, p_q + sa + tokenizer.eos_token))
        w_s = wake_train_pairs(ctrl, pairs, ep["eid"], steps=20, lr=5e-4, reset_first=True, verbose=True)

        replay_prompts = [p_pass] + [format_chat(tokenizer, SYS_SQUAD, sq) for sq, _ in ep["study_qas"]]
        pos_index_texts = [ep["title"], ep["context"]] + [sq for sq, _ in ep["study_qas"]]
        s_stats = sleep_consolidate_fast_v2(
            ctrl,
            eid=ep["eid"],
            domain_name=ep["title"],
            replay_prompts=replay_prompts,
            pos_index_texts=pos_index_texts,
            neg_raw_tokens=running_neg_raw,
            ep_pos_ctr_cache=ep_pos_ctr_cache,
            base_neg_ctr=base_neg_ctr,
            steps=18,
            lr_ffn=5e-4,
            null_space_weight=8.0,
            max_replay_toks=48,
            verbose=True,
        )
        for lidx in ctrl.blocks:
            running_neg_raw[lidx] = torch.cat([running_neg_raw[lidx], s_stats["pos_raw"][lidx][:120]], dim=0)
        lifecycle.append({"eid": ep["eid"], "type": "squad", "wake_s": w_s, "sleep_s": s_stats["sleep_s"], "hot": list(ctrl.hot_eids), "gtt_gb": get_gtt_gb()})

    # Episodes 6..10: CLINC150 Class-Incremental Domains (20 intents total!)
    for ep in clinc_eps:
        print(f"\n  >>> [CLINC150 Episode] {ep['eid']} ({ep['intents']}) <<<", flush=True)
        pairs = []
        replay_prompts = []
        pos_index_texts = []
        for it in ep["train"]:
            p_q = format_chat(tokenizer, SYS_CLINC, f"Classify the intent of this user utterance: \"{it['text']}\"")
            pairs.append((p_q, p_q + it["intent"] + tokenizer.eos_token))
            replay_prompts.append(p_q)
            pos_index_texts.append(it["text"])
        w_s = wake_train_pairs(ctrl, pairs, ep["eid"], steps=22, lr=5e-4, reset_first=True, verbose=True)

        s_stats = sleep_consolidate_fast_v2(
            ctrl,
            eid=ep["eid"],
            domain_name=ep["eid"],
            replay_prompts=replay_prompts,
            pos_index_texts=pos_index_texts,
            neg_raw_tokens=running_neg_raw,
            ep_pos_ctr_cache=ep_pos_ctr_cache,
            base_neg_ctr=base_neg_ctr,
            steps=18,
            lr_ffn=5e-4,
            null_space_weight=8.0,
            max_replay_toks=12,
            verbose=True,
        )
        for lidx in ctrl.blocks:
            running_neg_raw[lidx] = torch.cat([running_neg_raw[lidx], s_stats["pos_raw"][lidx][:120]], dim=0)
        lifecycle.append({"eid": ep["eid"], "type": "clinc", "wake_s": w_s, "sleep_s": s_stats["sleep_s"], "hot": list(ctrl.hot_eids), "gtt_gb": get_gtt_gb()})

    results["lifecycle"] = lifecycle
    results["shadow_ram_kb_10eps"] = ctrl.shadow_router_ram_kb()
    results["ssd_pool_q8_mb_10eps"] = ctrl.ssd_pool_mb(use_q8=True)
    results["hot_vram_mb_capped"] = ctrl.hot_experts_vram_mb()

    # Calibrate Shadow Gate Threshold cleanly using ONLY training queries + neutral buffer (zero test leakage!)
    train_pos_sc, neut_max_sc = [], []
    for ep in squad_eps:
        for sq, _ in ep["study_qas"][:2]:
            sc, _ = ctrl.prefill_shadow_scan(sq, format_user_only, top_k_tokens=3)
            train_pos_sc.append(sc[ep["eid"]])
    for ep in clinc_eps:
        for it in ep["train"][:3]:
            sc, _ = ctrl.prefill_shadow_scan(it["text"], format_user_only, top_k_tokens=3)
            train_pos_sc.append(sc[ep["eid"]])
    for nt in NEGATIVE_CALIB_TEXTS:
        sc, _ = ctrl.prefill_shadow_scan(nt, format_user_only, top_k_tokens=3)
        neut_max_sc.append(max(sc.values()))
    gate_thresh = max(0.25, min(0.55, 0.5 * (max(neut_max_sc) + statistics.mean(train_pos_sc))))
    print(
        f"\n  [Shadow Calibration (Train+Neutral ONLY)] pos_mean={statistics.mean(train_pos_sc):.3f}, "
        f"neutral_max={max(neut_max_sc):.3f} -> gate_thresh={gate_thresh:.3f} | "
        f"ShadowRAM(10 eps)={ctrl.shadow_router_ram_kb():.1f}KB | SSD(Q8)={ctrl.ssd_pool_mb(True):.1f}MB",
        flush=True,
    )
    results["shadow_gate_thresh"] = gate_thresh

    # =========================================================================
    # METHOD 4: LoRARetriever Baseline (External TF-IDF Retriever + Same 10 SSD Experts!)
    # =========================================================================
    print("\n--- [Method 4] LoRARetriever (External TF-IDF Retriever + Same 10 SSD Experts, max_hot=2) ---", flush=True)
    all_ep_ids = [ep["eid"] for ep in squad_eps] + [ep["eid"] for ep in clinc_eps]
    all_ep_docs = (
        [f"{ep['title']} {ep['context']}" for ep in squad_eps]
        + [" ".join(it["text"] for it in ep["train"]) for ep in clinc_eps]
    )
    ext_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    ext_mat = ext_vec.fit_transform(all_ep_docs)

    def loraretriever_router(q: str, track: str):
        sims = (ext_mat @ ext_vec.transform([q]).T).toarray().ravel()
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        if best_sim >= 0.08:
            eid = all_ep_ids[best_i]
            _, _, lats = ctrl.ensure_experts_hot([eid], use_q8_file=True)
            return eid, None, sum(lats)
        return None, None, 0.0

    results["loraretriever_ext"] = eval_all_tracks(
        ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items,
        "LoRARetriever (Ext+SSD)", router_fn=loraretriever_router, fixed_mode="base"
    )

    # =========================================================================
    # METHOD 5: Shadow-Row Native MoE Sleep v2 (BF16 Base + Q8 SSD 15.1MB, max_hot=2/10)
    # =========================================================================
    print("\n--- [Method 5] Shadow-Row Native MoE Sleep v2 (BF16 Base + Q8 SSD, max_hot=2/10) ---", flush=True)
    def shadow_router(q: str, track: str):
        sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
        best_eid, best_sc = max(sc.items(), key=lambda x: x[1])
        if best_sc >= gate_thresh:
            _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            return best_eid, None, sum(lats)
        return None, None, 0.0

    results["sleep_v2_bf16_base"] = eval_all_tracks(
        ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items,
        "Sleep-v2 (BF16+Q8SSD)", router_fn=shadow_router, fixed_mode="base"
    )

    # =========================================================================
    # METHOD 6: Shadow-Row Native MoE Sleep v2 (Weight-Only Q8 Base ~29.9GB + Q8 SSD 15.1MB)
    # =========================================================================
    print("\n--- [Method 6] Shadow-Row Native MoE Sleep v2 (Weight-Only Q8 Base + Q8 SSD, max_hot=2/10) ---", flush=True)
    alloc_before = torch.cuda.memory_allocated() / (1024 ** 3)
    ctrl.quantize_base_to_int8()
    alloc_after = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"  Quantized Base -> Q8 INT8: Torch Alloc {alloc_before:.2f}GB -> {alloc_after:.2f}GB (saved {alloc_before-alloc_after:.2f}GB!)", flush=True)
    results["q8_base_alloc_gb"] = {"before": alloc_before, "after": alloc_after, "saved": alloc_before - alloc_after}

    results["sleep_v2_q8_base"] = eval_all_tracks(
        ctrl, squad_eps, clinc_eps, mmlu_items, gsm8k_items,
        "Sleep-v2 (Q8Base+Q8SSD)", router_fn=shadow_router, fixed_mode="base"
    )

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nPHASE 2 STEP 1 COMPLETE! Saved full table -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
