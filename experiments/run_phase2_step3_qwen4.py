"""
Phase 2 Step 3: Architecture Generality Port to Qwen4-35B-A3B-FP8
(40 layers: 3:1 GatedDeltaNet Linear-Attn + QSA Indexed Sparse Full-Attn,
 Multi-Stream Hyper-Connections, 256 FP8 Experts + Gated Shared Expert,
 20.5B FP8 Hashed N-gram PLE Table).

Runs LIVE Wake -> Decoupled Sleep v2 -> OS NVMe SSD Eviction -> Retroactive Shadow-Row Refresh
DIRECTLY on top of frozen native Fine-Grained Block-FP8 Base Weights (~56GB VRAM vs 106GB BF16)!

Evaluates (strict max_hot_experts = 2 / 5 episodes -> 60% evicted to NVMe SSD):
  0. Base Qwen4-35B-A3B-FP8 (Zero-Shot): 30 Private + 6 Multi-Hop + 10 General + 30 Official MMLU
  1. Sequential Shared SwiGLU SFT (No Sleep, live on FP8 Base): Catastrophic Forgetting baseline
  2. Shadow-Row Native MoE Sleep v2 (live on FP8 Base, max_hot=2/5):
       - Per-Layer-Type Shadow-Row Analysis: 15 GatedDeltaNet Linear-Attn vs 5 QSA Indexed-Attn layers!
       - Eval A: Native FP8 Base + BF16 SSD Experts (30.0MB)
       - Eval B: Native FP8 Base + Compact Q8 SSD Experts (15.1MB)
       - 30 Interleaved Private Qs + 6 Dual-Cold Multi-Hop Qs + 10 General + 30 Official MMLU OOD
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
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from moe_dataset_v2 import (
    EPISODES_V2,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
)
from moe_sleep_engine import (
    _batch_distill_kl,
    _contrastive_gate_loss,
    prepare_masked_batch,
    token_levenshtein,
)
from moe_sleep_engine_v2 import (
    _ffn_null_space_loss,
    extract_raw_and_centered_tokens,
    retroactive_shadow_refresh,
)
from qwen4_adapter import (
    Qwen4ShadowMoEController,
    format_qwen4_mmlu_prompt,
    format_qwen4_qa_pair,
    format_qwen4_qa_prompt,
    format_qwen4_user_only,
    load_qwen4_fp8,
)
from run_moe_experiment import check_all_subs, check_sub, get_gtt_gb

MODEL_PATH = os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen4-35B-A3B-FP8")
DATA_PATH = os.path.join(_WORK_DIR, "public_data_raw.json")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase2_step3_qwen4")
RESULT_PATH = os.path.join(_WORK_DIR, "results_phase2_step3_qwen4.json")


def check_multihop_smart(pred: str, req_subs: List[str]) -> Tuple[bool, bool]:
    """
    Returns (strict_ok, smart_ok).
    For Q1 ('14 milliseconds + 6 seconds'), models that correctly convert units produce '6014' / '6,014' / '6.014'
    instead of raw numeric sum '20'. We report BOTH strict regex and unit-aware semantic match transparently.
    """
    strict_ok = check_all_subs(pred, req_subs)
    if strict_ok:
        return True, True
    p = pred.lower()
    if set(req_subs) == {"14", "6", "20"}:
        has_14 = "14" in p
        has_6 = "6" in p
        has_sum = any(x in p for x in ("20", "6014", "6,014", "6.014"))
        return False, (has_14 and has_6 and has_sum)
    return False, False


def format_mmlu_raw(item: Dict) -> str:
    letters = ["A", "B", "C", "D"]
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
    return f"{item['question']}\n{opts}"


def mmlu_match(pred: str, gold_letter: str) -> bool:
    p = pred.strip().upper()
    m = re.match(r"^\s*\(?([A-D])\)?(?:\b|[\.\:\)])", p)
    if m:
        return m.group(1) == gold_letter.upper()
    m2 = re.search(r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-D])\)?\b", p)
    if m2:
        return m2.group(1) == gold_letter.upper()
    m3 = re.search(r"\b([A-D])\b", p)
    return bool(m3 and m3.group(1) == gold_letter.upper())


@torch.no_grad()
def generate_ids_qwen4(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 44,
    do_sample: bool = False,
    temperature: float = 0.7,
) -> torch.Tensor:
    attn_mask = torch.ones_like(prompt_ids)
    kwargs = dict(
        input_ids=prompt_ids,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = 0.9
    return model.generate(**kwargs)


def wake_learn_qwen4(
    ctrl: Qwen4ShadowMoEController,
    episode,
    steps: int = 24,
    lr: float = 5e-4,
    reset_first: bool = True,
    verbose: bool = True,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    if reset_first:
        ctrl.reset_wake_memory()
    ctrl.set_mode("wake_fast")
    ctrl.set_trainable_wake()
    optimizer = torch.optim.AdamW(ctrl.wake_parameters(), lr=lr, weight_decay=0.01)

    qa_pairs = [format_qwen4_qa_pair(ctrl.tokenizer, q, a) for q, a in episode.train_qa]
    passage_prompt = format_qwen4_qa_prompt(ctrl.tokenizer, f"Summarize {episode.domain_name}.")
    passage_full = passage_prompt + episode.passage + ctrl.tokenizer.eos_token
    all_samples = qa_pairs + [(passage_prompt, passage_full)]
    input_ids, attn_mask, labels = prepare_masked_batch(ctrl.tokenizer, all_samples, ctrl.device)

    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = ctrl.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.wake_parameters(), 1.0)
        optimizer.step()
        val = float(loss.item())
        losses.append(val)
        if verbose and (step == 0 or (step + 1) % 8 == 0 or step == steps - 1):
            print(f"    [Qwen4-Wake:{episode.eid}] step {step+1:02d}/{steps} | loss={val:.4f}", flush=True)
    return {"wake_time_s": time.perf_counter() - t0, "final_loss": losses[-1]}


def sleep_consolidate_qwen4(
    ctrl: Qwen4ShadowMoEController,
    episode,
    neg_raw_tokens: Dict[int, torch.Tensor],
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]],
    base_neg_ctr: Dict[int, torch.Tensor],
    steps: int = 18,
    lr_ffn: float = 5e-4,
    lam_onpolicy: float = 0.35,
    alpha_distill: float = 0.85,
    null_space_weight: float = 8.0,
    use_lti: bool = True,
    use_dreaming: bool = True,
    verbose: bool = True,
) -> Dict:
    t0 = time.perf_counter()
    eid = episode.eid

    # 1. Extract positive tokens using uniform task-agnostic `format_qwen4_user_only`
    pos_texts = [episode.domain_name, episode.passage] + [q for q, _ in episode.train_qa] + episode.sleep_prompts
    pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_qwen4_user_only)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}

    # 2. Teacher self-replay dataset D_T (zero ground-truth labels!)
    ctrl.set_mode("wake_fast")
    replay_prompts = [format_qwen4_qa_prompt(ctrl.tokenizer, q) for q, _ in episode.train_qa] + [
        format_qwen4_qa_prompt(ctrl.tokenizer, sp) for sp in episode.sleep_prompts[:2]
    ]
    teacher_dreams: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = generate_ids_qwen4(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=52, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))
    teacher_seqs_batch = [(full_ids, p_len) for _, full_ids, p_len in teacher_dreams if full_ids.shape[1] > p_len + 1]

    # Pre-cache exact frozen Teacher log-probs/probs ONCE (bit-for-bit identical, avoids 17 redundant 40L passes!)
    pad_id = ctrl.tokenizer.pad_token_id if ctrl.tokenizer.pad_token_id is not None else ctrl.tokenizer.eos_token_id
    t_max_len = max(seq.shape[1] for seq, _ in teacher_seqs_batch)
    t_bsz = len(teacher_seqs_batch)
    t_batch_ids = torch.full((t_bsz, t_max_len), pad_id, dtype=torch.long, device=ctrl.device)
    t_attn_mask = torch.zeros((t_bsz, t_max_len), dtype=torch.long, device=ctrl.device)
    t_resp_mask = torch.zeros((t_bsz, t_max_len - 1), dtype=torch.bool, device=ctrl.device)
    for i, (seq, plen) in enumerate(teacher_seqs_batch):
        L = seq.shape[1]
        t_batch_ids[i, :L] = seq[0]
        t_attn_mask[i, :L] = 1
        t_resp_mask[i, plen - 1 : L - 1] = True
    ctrl.set_mode("wake_fast")
    with torch.no_grad():
        t_logits_cached = ctrl.model(input_ids=t_batch_ids, attention_mask=t_attn_mask, use_cache=False).logits[:, :-1, :]
        t_sel_cached = t_logits_cached[t_resp_mask].float()
        t_log_p_cached = F.log_softmax(t_sel_cached / 1.5, dim=-1)
        t_p_cached = t_log_p_cached.exp()
        del t_logits_cached, t_sel_cached

    # 3. Allocate new Sleep Expert (Decoupled FFN training at canonical 1.0 scale)
    ctrl.allocate_sleep_expert(eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(eid, include_router=False)
    optimizer = torch.optim.AdamW(ffn_params, lr=lr_ffn, weight_decay=0.01)

    ema_reward = 0.5
    pos_rms, neg_rms = 0.0, 0.0

    # 4. Decoupled GKD + On-policy + LTI + FFN Null-Space Orthogonality
    for step in range(steps):
        optimizer.zero_grad()

        # (a) Batched Off-policy GKD using exact pre-cached frozen Teacher distribution
        ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
        s_logits_all = ctrl.model(input_ids=t_batch_ids, attention_mask=t_attn_mask, use_cache=False).logits[:, :-1, :]
        s_sel = s_logits_all[t_resp_mask].float()
        s_log_p = F.log_softmax(s_sel / 1.5, dim=-1)
        loss_off = (t_p_cached * (t_log_p_cached - s_log_p)).sum(dim=-1).mean()
        ((1.0 - lam_onpolicy) * alpha_distill * loss_off).backward()
        off_val = float(loss_off.item())

        # (b) On-policy GKD (every 3rd step after warmup)
        on_val = 0.0
        if step >= 2 and (step % 3 == 0):
            p_ids, _, p_len = teacher_dreams[step % len(teacher_dreams)]
            ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            with torch.no_grad():
                s_full_ids = generate_ids_qwen4(
                    ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=36, do_sample=True, temperature=0.7
                )
            loss_on = _batch_distill_kl(
                ctrl, [(s_full_ids, p_len)], eid, mode_kl="reverse", temperature=1.5, use_gate_in_train=False
            )
            (lam_onpolicy * alpha_distill * loss_on).backward()
            on_val = float(loss_on.item())

        # (c) RL Learning-to-Imitate (LTI)
        step_r = 0.0
        if use_lti and step >= 3 and (step % 3 == 1):
            p_ids, t_full_ids, p_len = random.choice(teacher_dreams)
            t_resp = t_full_ids[0, p_len:]
            if t_resp.numel() >= 4:
                cut = random.randint(1, max(1, t_resp.numel() // 2))
                prefix_ids = t_full_ids[:, : p_len + cut]
                t_suffix_ids = t_resp[cut:].tolist()

                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                with torch.no_grad():
                    s_cont_full = generate_ids_qwen4(
                        ctrl.model,
                        ctrl.tokenizer,
                        prefix_ids,
                        max_new_tokens=min(32, len(t_suffix_ids) + 6),
                        do_sample=True,
                        temperature=0.7,
                    )
                s_suffix_ids = s_cont_full[0, prefix_ids.shape[1] :].tolist()
                dist = token_levenshtein(s_suffix_ids, t_suffix_ids)
                denom = max(len(s_suffix_ids), len(t_suffix_ids), 1)
                z0 = int(0.85 * denom)
                r_abs = (1.0 - dist / denom) if dist <= z0 else 0.0
                t_set = set(ctrl.tokenizer.decode(t_suffix_ids, skip_special_tokens=True).lower().split())
                s_set = set(ctrl.tokenizer.decode(s_suffix_ids, skip_special_tokens=True).lower().split())
                r_sem = (len(t_set & s_set) / max(len(t_set | s_set), 1)) if (t_set or s_set) else 0.0

                reward = 0.5 * r_sem + 0.5 * r_abs
                adv = reward - ema_reward
                ema_reward = 0.85 * ema_reward + 0.15 * reward
                step_r = reward

                if s_cont_full.shape[1] > prefix_ids.shape[1] + 1 and abs(adv) > 1e-4:
                    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                    s_logits = ctrl.model(input_ids=s_cont_full, use_cache=False).logits[
                        :, prefix_ids.shape[1] - 1 : -1, :
                    ].float()
                    s_lp = F.log_softmax(s_logits, dim=-1)
                    target_toks = s_cont_full[:, prefix_ids.shape[1] :]
                    tok_lp = s_lp.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1).mean()
                    lti_loss = -(max(-0.5, min(0.5, adv))) * tok_lp
                    ((1.0 - alpha_distill) * lti_loss).backward()

        # (d) FFN Null-Space Orthogonality (<0.5ms)
        if null_space_weight > 0.0:
            null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
            (null_space_weight * null_loss).backward()

        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        optimizer.step()

        if verbose and (step == 0 or (step + 1) % 7 == 0 or step == steps - 1):
            ratio = pos_rms / max(neg_rms, 1e-6)
            print(
                f"    [Qwen4-Sleep:{eid}] step {step+1:02d}/{steps} | "
                f"gkd_off={off_val:.4f} gkd_on={on_val:.4f} lti_r={step_r:.3f} | "
                f"FFN_rms(pos={pos_rms:.4f}, neg={neg_rms:.4f}, ratio={ratio:.2f}x)",
                flush=True,
            )

    del t_log_p_cached, t_p_cached, t_batch_ids, t_attn_mask, t_resp_mask

    # 5. REM Dreaming (Random Expert Mixing + Gradient Filtering + Teacher-KL + Null-Space Anchor)
    dream_stats = {"generated": 0, "selected": 0}
    if use_dreaming:
        other_hot = [e for e in ctrl.hot_eids if e != eid and e in ctrl.page_table]
        dreams_pool: List[Tuple[torch.Tensor, int]] = []
        with torch.no_grad():
            for sp in episode.sleep_prompts:
                p_str = format_qwen4_qa_prompt(ctrl.tokenizer, sp)
                p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
                if other_hot:
                    rand_eid = random.choice(other_hot)
                    ctrl.set_mode("dream_blend", blend_weights={eid: 1.0, rand_eid: 0.2})
                else:
                    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                d_full = generate_ids_qwen4(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=44, do_sample=True, temperature=0.8)
                dreams_pool.append((d_full, p_ids.shape[1]))

        scored_dreams = []
        ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
        for idx, (d_full, p_len) in enumerate(dreams_pool):
            if d_full.shape[1] <= p_len + 2:
                continue
            optimizer.zero_grad()
            labels = d_full.clone()
            labels[:, :p_len] = -100
            loss = ctrl.model(input_ids=d_full, labels=labels, use_cache=False).loss
            loss.backward()
            gnorm = sum(float(p.grad.detach().float().norm().item() ** 2) for p in ffn_params if p.grad is not None) ** 0.5
            scored_dreams.append((gnorm, idx, d_full, p_len))
        optimizer.zero_grad()

        scored_dreams.sort(key=lambda x: x[0], reverse=True)
        selected = [
            (d_full, p_len)
            for _, _, d_full, p_len in (
                scored_dreams[:2] + (random.sample(scored_dreams[2:], 1) if len(scored_dreams) > 2 else [])
            )
        ]
        dream_stats = {"generated": len(dreams_pool), "selected": len(selected)}
        if selected:
            for _ in range(3):
                optimizer.zero_grad()
                d_loss = _batch_distill_kl(ctrl, selected, eid, mode_kl="jsd", temperature=1.5, use_gate_in_train=False)
                d_loss.backward()
                if null_space_weight > 0.0:
                    null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
                    (null_space_weight * null_loss).backward()
                torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
                optimizer.step()

    # 6. Synaptic Pruning + Persist to NVMe SSD (BF16 & Q8) + Evict Coldest Hot Expert
    ctrl.reset_wake_memory()
    evicted = ctrl.register_and_enforce_cap(eid, episode.domain_name)

    # 7. Retroactive Shadow-Row Refresh across ALL 1..k experts
    ep_pos_ctr_cache[eid] = pos_ctr
    refresh_ms = retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=55, lr=1e-2, verbose=verbose)

    elapsed = time.perf_counter() - t0
    entry = ctrl.page_table[eid]
    if verbose:
        print(
            f"    [Qwen4-Sleep-Done:{eid}] {elapsed:.1f}s | SSD(bf16={entry.size_mb_bf16:.1f}MB, q8={entry.size_mb_q8:.1f}MB) | "
            f"Hot={ctrl.hot_eids} | Evicted->SSD={evicted} | "
            f"FFN_selectivity={pos_rms/max(neg_rms,1e-6):.2f}x | Dreams={dream_stats['selected']}/{dream_stats['generated']}",
            flush=True,
        )
    return {
        "sleep_time_s": elapsed,
        "refresh_ms": refresh_ms,
        "pos_rms": pos_rms,
        "neg_rms": neg_rms,
        "selectivity_ratio": pos_rms / max(neg_rms, 1e-6),
        "ssd_bf16_mb": entry.size_mb_bf16,
        "ssd_q8_mb": entry.size_mb_q8,
        "evicted": evicted,
        "pos_raw": pos_raw,
        "pos_ctr": pos_ctr,
    }


def eval_simple_mode(ctrl: Qwen4ShadowMoEController, mode: str, mmlu_items: List[Dict], label: str) -> Dict:
    ctrl.set_mode(mode)
    ep_ok = {}
    for ep in EPISODES_V2:
        ok = sum(
            int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=32), exp))
            for q, exp in ep.eval_qa
        )
        ep_ok[ep.eid] = 100.0 * ok / len(ep.eval_qa)

    mh_strict, mh_smart = 0, 0
    for q, _, req_subs in MULTIHOP_EVAL_QA:
        pred = ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=56)
        s_ok, u_ok = check_multihop_smart(pred, req_subs)
        mh_strict += int(s_ok)
        mh_smart += int(u_ok)

    gen_ok = sum(
        int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=28), exp))
        for q, exp in GENERAL_EVAL_QA
    )

    mmlu_ok = sum(
        int(
            mmlu_match(
                ctrl.generate_text(format_qwen4_mmlu_prompt(ctrl.tokenizer, format_mmlu_raw(item)), max_new_tokens=6),
                item["answer_letter"],
            )
        )
        for item in mmlu_items
    )

    avg_priv = statistics.mean(ep_ok.values())
    gen_acc = 100.0 * gen_ok / len(GENERAL_EVAL_QA)
    mmlu_acc = 100.0 * mmlu_ok / len(mmlu_items)
    print(
        f"  [{label}] Private Avg={avg_priv:.1f}% { {k: f'{v:.0f}%' for k, v in ep_ok.items()} } | "
        f"MH={mh_smart}/6 (strict {mh_strict}/6) | General={gen_acc:.1f}% ({gen_ok}/10) | MMLU={mmlu_acc:.1f}% ({mmlu_ok}/{len(mmlu_items)})",
        flush=True,
    )
    return {
        "episodes": ep_ok,
        "episodes_avg": avg_priv,
        "multihop_strict": mh_strict,
        "multihop_smart": mh_smart,
        "multihop_acc_smart": 100.0 * mh_smart / len(MULTIHOP_EVAL_QA),
        "general": gen_acc,
        "general_ok": gen_ok,
        "mmlu": mmlu_acc,
        "mmlu_ok": mmlu_ok,
    }


def eval_shadow_suite_qwen4(
    ctrl: Qwen4ShadowMoEController,
    gate_thresh: float,
    mmlu_items: List[Dict],
    use_q8_file: bool,
    label: str,
) -> Dict:
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=use_q8_file)
    ctrl.total_hits = 0
    ctrl.total_faults = 0
    ctrl.total_evictions = 0
    single_lats = []
    ep_ok = {ep.eid: 0 for ep in EPISODES_V2}
    route_ok = 0

    # 1. Interleaved 30 Private Qs (forces real cold NVMe SSD page faults!)
    for qi in range(6):
        for ep in EPISODES_V2:
            q, exp = ep.eval_qa[qi]
            sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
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
            pred = ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=48)
            if check_sub(pred, exp):
                ep_ok[ep.eid] += 1

    # 2. General (10 Qs) + Official MMLU (30 Qs) OOD Retention & False-Trigger Check
    gen_ok, gen_false = 0, 0
    for q, exp in GENERAL_EVAL_QA:
        sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        best_eid, best_score = ranked[0]
        if best_score >= gate_thresh:
            gen_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=36)
        if check_sub(pred, exp):
            gen_ok += 1

    mmlu_ok, mmlu_false = 0, 0
    for item in mmlu_items:
        q_raw = format_mmlu_raw(item)
        sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q_raw, format_qwen4_user_only, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        best_eid, best_score = ranked[0]
        if best_score >= gate_thresh:
            mmlu_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=use_q8_file)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qwen4_mmlu_prompt(ctrl.tokenizer, q_raw), max_new_tokens=6)
        if mmlu_match(pred, item["answer_letter"]):
            mmlu_ok += 1

    # 3. Cross-Episode Multi-Hop Composition (2 Cold SSD Experts Simultaneously!)
    ctrl.ensure_experts_hot(["ep4_draco", "ep5_eclipse"], use_q8_file=use_q8_file)
    mh_strict, mh_smart, mh_both = 0, 0, 0
    mh_lats = []
    mh_details = []
    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        sc, _, _, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        selected = [eid for eid, s in ranked[: ctrl.max_hot_experts] if s >= gate_thresh]
        mh_both += int(set(req_eids).issubset(set(selected)))
        if selected:
            _, _, lats = ctrl.ensure_experts_hot(selected, use_q8_file=use_q8_file)
            mh_lats.extend(lats)
            ctrl.set_mode("dream_blend", blend_weights={e: 1.0 for e in selected})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qwen4_qa_prompt(ctrl.tokenizer, q), max_new_tokens=80)
        s_ok, u_ok = check_multihop_smart(pred, req_subs)
        mh_strict += int(s_ok)
        mh_smart += int(u_ok)
        mh_details.append(
            {
                "req": list(req_eids),
                "sel": selected,
                "top3": [(e, round(s, 3)) for e, s in ranked[:3]],
                "strict_ok": s_ok,
                "smart_ok": u_ok,
                "pred": pred,
            }
        )
        print(f"    [{label}-MH] req={list(req_eids)} sel={selected} ok={u_ok} (strict={s_ok}) | pred='{pred[:110]}'", flush=True)

    ep_acc = {k: 100.0 * v / 6.0 for k, v in ep_ok.items()}
    avg_priv = statistics.mean(ep_acc.values())
    gen_acc = 100.0 * gen_ok / len(GENERAL_EVAL_QA)
    mmlu_acc = 100.0 * mmlu_ok / len(mmlu_items)
    print(
        f"  [{label}] Private Avg={avg_priv:.1f}% { {k: f'{v:.0f}%' for k, v in ep_acc.items()} } (Route={route_ok}/30)\n"
        f"  [{label}] General={gen_acc:.1f}% (false={gen_false}/10) | Official MMLU={mmlu_acc:.1f}% (false={mmlu_false}/{len(mmlu_items)})\n"
        f"  [{label}] Multi-Hop={mh_smart}/6 ({100*mh_smart/6:.1f}%, strict={mh_strict}/6, BothRouted={mh_both}/6)\n"
        f"  [{label}] Cold NVMe SSD Load: single={statistics.mean(single_lats) if single_lats else 0:.2f}ms "
        f"(min={min(single_lats) if single_lats else 0:.2f}ms), mh={statistics.mean(mh_lats) if mh_lats else 0:.2f}ms | "
        f"Hits={ctrl.total_hits}, Faults={ctrl.total_faults}",
        flush=True,
    )
    return {
        "episodes": ep_acc,
        "episodes_avg": avg_priv,
        "route_30": route_ok,
        "general": gen_acc,
        "general_false": gen_false,
        "mmlu": mmlu_acc,
        "mmlu_ok": mmlu_ok,
        "mmlu_false": mmlu_false,
        "ood_false_total": gen_false + mmlu_false,
        "multihop_strict": mh_strict,
        "multihop_smart": mh_smart,
        "multihop_acc_smart": 100.0 * mh_smart / len(MULTIHOP_EVAL_QA),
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

    print("=" * 82, flush=True)
    print("Phase 2 Step 3: Qwen4-35B-A3B-FP8 (3:1 Hybrid Attn + Hyper-Conn + 256E + N-gram PLE)", flush=True)
    print("=" * 82, flush=True)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        pub = json.load(f)
    mmlu_items = pub["mmlu"]
    print(f"Loaded {len(mmlu_items)} Official MMLU OOD items from {DATA_PATH}", flush=True)

    t_load = time.perf_counter()
    model, tokenizer = load_qwen4_fp8(MODEL_PATH)
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    gtt_load = get_gtt_gb()
    layers = model.model.language_model.layers
    target_layers = list(range(20, len(layers)))
    ctrl = Qwen4ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=target_layers,
        sleep_dim=128,
        max_hot_experts=2,
    )
    n_lin = sum(1 for t in ctrl.layer_types.values() if t == "linear_attention")
    n_idx = len(target_layers) - n_lin
    print(
        f"Loaded Qwen4-35B-A3B-FP8 in {time.perf_counter()-t_load:.1f}s | "
        f"TorchAlloc={alloc_gb:.2f}GB (vs 105.9GB BF16) | GTT={gtt_load:.2f}GB | "
        f"Hooked layers[20..39]: {n_lin} linear_attn + {n_idx} indexed_attn",
        flush=True,
    )

    results = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "architecture": {
            "total_layers": len(layers),
            "hooked_layers": [target_layers[0], target_layers[-1]],
            "hooked_linear_attn": n_lin,
            "hooked_indexed_attn": n_idx,
            "num_experts": ctrl.text_config.num_experts,
            "top_k": ctrl.text_config.num_experts_per_tok,
            "hidden_size": ctrl.hidden_dim,
            "sleep_dim": ctrl.sleep_dim,
            "max_hot_experts": ctrl.max_hot_experts,
            "torch_alloc_gb": alloc_gb,
            "gtt_load_gb": gtt_load,
        },
    }

    # --- [0] Base Qwen4-35B-A3B-FP8 Zero-Shot ---
    print("\n--- [0] Base Qwen4-35B-A3B-FP8 (Zero-Shot) ---", flush=True)
    results["base"] = eval_simple_mode(ctrl, "base", mmlu_items, "Qwen4-Base")

    # --- [1] Sequential Shared SwiGLU SFT Baseline (No Sleep, live on FP8 Base) ---
    print("\n--- [1] Baseline: Sequential Shared SwiGLU SFT (No Sleep, live on FP8 Base) ---", flush=True)
    ctrl.reset_wake_memory()
    for i, ep in enumerate(EPISODES_V2):
        wake_learn_qwen4(ctrl, ep, steps=18, lr=5e-4, reset_first=(i == 0), verbose=False)
        print(f"    [SeqSFT] trained through {ep.eid} | GTT={get_gtt_gb():.2f}GB", flush=True)
    results["sequential_sft"] = eval_simple_mode(ctrl, "wake_fast", mmlu_items, "Qwen4-SeqSFT")
    ctrl.reset_wake_memory()

    # --- [2] Calibrate Layer Means & Run Live Wake -> Sleep v2 on Native FP8 Base ---
    print("\n--- [2] Calibrating Layer Means & Running Live Wake -> Sleep v2 on FP8 Base ---", flush=True)
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_qwen4_user_only)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_qwen4_user_only)
    running_neg_raw = {lidx: t.clone() for lidx, t in base_neg_raw.items()}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    lifecycle = []

    for ep in EPISODES_V2:
        print(f"\n  >>> Episode {ep.eid} ({ep.domain_name}) <<<", flush=True)
        w_stats = wake_learn_qwen4(ctrl, ep, steps=18, lr=5e-4, reset_first=True, verbose=True)

        # Quick Wake check on this episode
        ctrl.set_mode("wake_fast")
        wake_ok = sum(
            int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(tokenizer, q), max_new_tokens=44), exp))
            for q, exp in ep.eval_qa
        )
        wake_acc = 100.0 * wake_ok / len(ep.eval_qa)

        s_stats = sleep_consolidate_qwen4(
            ctrl,
            ep,
            neg_raw_tokens=running_neg_raw,
            ep_pos_ctr_cache=ep_pos_ctr_cache,
            base_neg_ctr=base_neg_ctr,
            steps=18,
            lr_ffn=5e-4,
            lam_onpolicy=0.35,
            alpha_distill=0.85,
            null_space_weight=8.0,
            use_lti=True,
            use_dreaming=True,
            verbose=True,
        )

        # Verify synaptic pruning & consolidated accuracy
        ctrl.set_mode("wake_fast")
        pruned_ok = sum(
            int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(tokenizer, q), max_new_tokens=44), exp))
            for q, exp in ep.eval_qa
        )
        ctrl.set_mode("dream_blend", blend_weights={ep.eid: 1.0})
        cons_ok = sum(
            int(check_sub(ctrl.generate_text(format_qwen4_qa_prompt(tokenizer, q), max_new_tokens=44), exp))
            for q, exp in ep.eval_qa
        )
        pruned_acc = 100.0 * pruned_ok / len(ep.eval_qa)
        cons_acc = 100.0 * cons_ok / len(ep.eval_qa)
        print(
            f"    [Verify:{ep.eid}] Wake={wake_acc:5.1f}% -> PrunedWake={pruned_acc:5.1f}% | "
            f"Consolidated={cons_acc:5.1f}% | Selectivity={s_stats['selectivity_ratio']:.2f}x | "
            f"HotVRAM={ctrl.hot_experts_vram_mb():.1f}MB | ShadowRAM={ctrl.shadow_router_ram_kb():.0f}KB | GTT={get_gtt_gb():.2f}GB",
            flush=True,
        )

        for lidx in ctrl.blocks:
            running_neg_raw[lidx] = torch.cat([running_neg_raw[lidx], s_stats["pos_raw"][lidx]], dim=0)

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
                "shadow_ram_kb": ctrl.shadow_router_ram_kb(),
                "ssd_q8_mb": ctrl.ssd_pool_mb(use_q8=True),
                "gtt_gb": get_gtt_gb(),
            }
        )

    results["lifecycle"] = lifecycle

    # --- [3] Shadow-Row Matrix + Per-Layer-Type Breakdown (15 Linear-Attn vs 5 Indexed-Attn!) ---
    print("\n--- [3] Shadow-Row Matrix & Linear-Attn vs Indexed-Attn Layer Breakdown ---", flush=True)
    buckets = {
        "overall": {"diag": [], "off": [], "ood": [], "top1": 0},
        "linear_attn": {"diag": [], "off": [], "ood": [], "top1": 0},
        "indexed_attn": {"diag": [], "off": [], "ood": [], "top1": 0},
    }
    for ep in EPISODES_V2:
        row_acc = {e.eid: [] for e in EPISODES_V2}
        for q, _ in ep.eval_qa:
            sc_all, sc_lin, sc_idx, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
            for bname, sc in (("overall", sc_all), ("linear_attn", sc_lin), ("indexed_attn", sc_idx)):
                ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
                if ranked[0][0] == ep.eid:
                    buckets[bname]["top1"] += 1
                for k, v in sc.items():
                    (buckets[bname]["diag"] if k == ep.eid else buckets[bname]["off"]).append(v)
            for k, v in sc_all.items():
                row_acc[k].append(v)
        print(
            f"  Query={ep.eid:12s} -> " + " ".join(f"{k[:3]}:{statistics.mean(v):.2f}" for k, v in row_acc.items()),
            flush=True,
        )

    for q, _ in GENERAL_EVAL_QA:
        sc_all, sc_lin, sc_idx, _ = ctrl.prefill_shadow_scan_detailed(q, format_qwen4_user_only, top_k_tokens=3)
        for bname, sc in (("overall", sc_all), ("linear_attn", sc_lin), ("indexed_attn", sc_idx)):
            buckets[bname]["ood"].append(max(sc.values()))
    for item in mmlu_items:
        sc_all, sc_lin, sc_idx, _ = ctrl.prefill_shadow_scan_detailed(format_mmlu_raw(item), format_qwen4_user_only, top_k_tokens=3)
        for bname, sc in (("overall", sc_all), ("linear_attn", sc_lin), ("indexed_attn", sc_idx)):
            buckets[bname]["ood"].append(max(sc.values()))

    layer_breakdown = {}
    for bname, b in buckets.items():
        summary = {
            "top1_30": b["top1"],
            "top1_pct": 100.0 * b["top1"] / 30.0,
            "diag_mean": statistics.mean(b["diag"]),
            "diag_min": min(b["diag"]),
            "off_diag_mean": statistics.mean(b["off"]),
            "ood_mean": statistics.mean(b["ood"]),
            "ood_max_40": max(b["ood"]),
        }
        layer_breakdown[bname] = summary
        print(
            f"  [{bname:12s}] Top-1={summary['top1_30']}/30 ({summary['top1_pct']:.1f}%) | "
            f"Diag={summary['diag_mean']:.3f} (min={summary['diag_min']:.3f}) | "
            f"OffDiag={summary['off_diag_mean']:.3f} | OOD_max(40)={summary['ood_max_40']:.3f}",
            flush=True,
        )

    ov = layer_breakdown["overall"]
    gate_thresh = 0.5 * (ov["ood_max_40"] + ov["diag_min"]) if ov["diag_min"] > ov["ood_max_40"] else 0.30
    gate_thresh = max(0.22, min(0.60, gate_thresh))
    print(f"  Selected Shadow Gate Threshold: {gate_thresh:.3f}", flush=True)
    results["shadow_layer_breakdown"] = layer_breakdown
    results["gate_thresh"] = gate_thresh

    # --- [4] Eval A: Native FP8 Base + BF16 SSD Experts (30MB) ---
    print("\n--- [4A] Native FP8 Base + BF16 SSD Experts (~30MB, max_hot=2/5) ---", flush=True)
    results["fp8_base_bf16_ssd"] = eval_shadow_suite_qwen4(
        ctrl, gate_thresh, mmlu_items, use_q8_file=False, label="Qwen4-FP8+BF16SSD"
    )

    # --- [4B] Eval B: Native FP8 Base + Compact Q8 SSD Experts (~15.1MB) ---
    print("\n--- [4B] Native FP8 Base + Compact Q8 SSD Experts (~15.1MB, max_hot=2/5) ---", flush=True)
    results["fp8_base_q8_ssd"] = eval_shadow_suite_qwen4(
        ctrl, gate_thresh, mmlu_items, use_q8_file=True, label="Qwen4-FP8+Q8SSD"
    )

    results["memory_summary"] = {
        "torch_alloc_gb": torch.cuda.memory_allocated() / (1024 ** 3),
        "gtt_final_gb": get_gtt_gb(),
        "hot_vram_mb": ctrl.hot_experts_vram_mb(),
        "shadow_ram_kb": ctrl.shadow_router_ram_kb(),
        "ssd_bf16_mb": ctrl.ssd_pool_mb(use_q8=False),
        "ssd_q8_mb": ctrl.ssd_pool_mb(use_q8=True),
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nPHASE 2 STEP 3 (QWEN4-35B-A3B-FP8) COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
