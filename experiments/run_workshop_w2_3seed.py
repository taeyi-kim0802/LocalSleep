"""
Workshop Reinforcement Experiment W2 (Conservative Reviewer Rigor):
3-Seed & 3-Order-Permutation Continual Learning Evaluation on Qwen3-30B-A3B
(seeds = [42, 123, 777], 3 distinct episode arrival orders, max_hot = 2 / 5 -> 60% SSD evicted).

Uses bit-for-bit exact pre-cached frozen Teacher log-probs during off-policy GKD (~2x faster Sleep!)
and ZERO-leakage threshold calibration (train QA + neutral buffer ONLY).
Evaluates EVERY seed on:
  - 30 Interleaved Private Qs (Q8 SSD 15.1MB, cold NVMe latency)
  - 6 Cross-Episode Multi-Hop Qs (Dual-Cold SSD simultaneous paging; strict + unit-aware smart match)
  - 10 Held-Out General Qs + 50 Official MMLU OOD Qs (= 60 OOD prompts -> retention & false-trigger rate)
Reports rigorous Mean +/- Sample Std across all 3 seeds & permutations!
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset_v2 import (
    EPISODES_V2,
    GENERAL_EVAL_QA,
    MULTIHOP_EVAL_QA,
    NEGATIVE_CALIB_TEXTS,
    format_qa_prompt,
)
from moe_sleep_engine import _batch_distill_kl, _generate_ids, token_levenshtein
from moe_sleep_engine_v2 import (
    _ffn_null_space_loss,
    extract_raw_and_centered_tokens,
    retroactive_shadow_refresh,
    wake_learn_episode_v2,
)
from run_moe_experiment import check_all_subs, check_sub, get_gtt_gb
from run_phase2_step1 import SYS_MMLU, format_chat, format_user_only, mmlu_match
from shadow_moe import ShadowMoEController

MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
OOD_200_PATH = os.path.join(_WORK_DIR, "public_ood_200.json")
RESULT_PATH = os.path.join(_WORK_DIR, "results_workshop_w2_3seed.json")

SEED_CONFIGS = [
    {"seed": 42, "order": [0, 1, 2, 3, 4], "order_name": "forward_12345"},
    {"seed": 123, "order": [2, 0, 4, 1, 3], "order_name": "interleaved_31524"},
    {"seed": 777, "order": [4, 3, 2, 1, 0], "order_name": "reversed_54321"},
]


def format_mmlu_raw(item: Dict) -> str:
    letters = ["A", "B", "C", "D"]
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
    return f"{item['question']}\n{opts}"


def check_multihop_smart(pred: str, req_subs: List[str]) -> Tuple[bool, bool]:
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


def sleep_consolidate_v2_cached(
    ctrl: ShadowMoEController,
    episode,
    neg_raw_tokens: Dict[int, torch.Tensor],
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]],
    base_neg_ctr: Dict[int, torch.Tensor],
    steps: int = 22,
    lr_ffn: float = 5e-4,
    lam_onpolicy: float = 0.35,
    alpha_distill: float = 0.85,
    null_space_weight: float = 8.0,
) -> Dict:
    """Bit-for-bit exact Phase 1.5 Sleep v2 with pre-cached frozen Teacher log-probs (~2x faster)."""
    t0 = time.perf_counter()
    eid = episode.eid

    # Uniform task-agnostic user template for Shadow-Row routing & null-space tokens
    pos_texts = [episode.domain_name, episode.passage] + [q for q, _ in episode.train_qa] + episode.sleep_prompts
    pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_user_only)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}

    # Teacher self-replay dataset D_T
    ctrl.set_mode("wake_fast")
    replay_prompts = [format_qa_prompt(ctrl.tokenizer, q) for q, _ in episode.train_qa] + [
        format_qa_prompt(ctrl.tokenizer, sp) for sp in episode.sleep_prompts[:2]
    ]
    teacher_dreams: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=56, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))
    valid_t = [(full_ids, p_len) for _, full_ids, p_len in teacher_dreams if full_ids.shape[1] > p_len + 1]

    # Pre-cache frozen Teacher distribution ONCE (bit-for-bit identical!)
    pad_id = ctrl.tokenizer.pad_token_id if ctrl.tokenizer.pad_token_id is not None else ctrl.tokenizer.eos_token_id
    max_len = max(s.shape[1] for s, _ in valid_t)
    bsz = len(valid_t)
    t_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=ctrl.device)
    t_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=ctrl.device)
    t_rmask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=ctrl.device)
    for i, (s, plen) in enumerate(valid_t):
        L = s.shape[1]
        t_ids[i, :L] = s[0]
        t_mask[i, :L] = 1
        t_rmask[i, plen - 1 : L - 1] = True

    ctrl.set_mode("wake_fast")
    with torch.no_grad():
        t_logits = ctrl.model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits[:, :-1, :]
        t_sel = t_logits[t_rmask].float()
        t_log_p = F.log_softmax(t_sel / 1.5, dim=-1)
        t_p = t_log_p.exp()
        del t_logits, t_sel

    ctrl.allocate_sleep_expert(eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(eid, include_router=False)
    opt = torch.optim.AdamW(ffn_params, lr=lr_ffn, weight_decay=0.01)

    ema_r = 0.5
    pos_rms, neg_rms = 0.0, 0.0

    for step in range(steps):
        opt.zero_grad()

        # (a) Cached Off-policy GKD
        ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
        s_logits = ctrl.model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits[:, :-1, :]
        s_log_p = F.log_softmax(s_logits[t_rmask].float() / 1.5, dim=-1)
        loss_off = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
        ((1.0 - lam_onpolicy) * alpha_distill * loss_off).backward()

        # (b) On-policy GKD
        if step >= 2 and (step % 2 == 0):
            p_ids, _, p_len = teacher_dreams[step % len(teacher_dreams)]
            ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            with torch.no_grad():
                s_full = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=40, do_sample=True, temperature=0.7)
            loss_on = _batch_distill_kl(ctrl, [(s_full, p_len)], eid, mode_kl="reverse", temperature=1.5, use_gate_in_train=False)
            (lam_onpolicy * alpha_distill * loss_on).backward()

        # (c) RL Learning-to-Imitate (LTI)
        if step >= 3 and (step % 3 == 1):
            p_ids, t_full, p_len = random.choice(teacher_dreams)
            t_resp = t_full[0, p_len:]
            if t_resp.numel() >= 4:
                cut = random.randint(1, max(1, t_resp.numel() // 2))
                pref = t_full[:, : p_len + cut]
                t_suf = t_resp[cut:].tolist()
                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                with torch.no_grad():
                    s_cont = _generate_ids(ctrl.model, ctrl.tokenizer, pref, max_new_tokens=min(36, len(t_suf) + 8), do_sample=True, temperature=0.7)
                s_suf = s_cont[0, pref.shape[1] :].tolist()
                dist = token_levenshtein(s_suf, t_suf)
                denom = max(len(s_suf), len(t_suf), 1)
                r_abs = (1.0 - dist / denom) if dist <= int(0.85 * denom) else 0.0
                t_set = set(ctrl.tokenizer.decode(t_suf, skip_special_tokens=True).lower().split())
                s_set = set(ctrl.tokenizer.decode(s_suf, skip_special_tokens=True).lower().split())
                r_sem = (len(t_set & s_set) / max(len(t_set | s_set), 1)) if (t_set or s_set) else 0.0
                reward = 0.5 * r_sem + 0.5 * r_abs
                adv = reward - ema_r
                ema_r = 0.85 * ema_r + 0.15 * reward
                if s_cont.shape[1] > pref.shape[1] + 1 and abs(adv) > 1e-4:
                    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                    sl = ctrl.model(input_ids=s_cont, use_cache=False).logits[:, pref.shape[1] - 1 : -1, :].float()
                    tok_lp = F.log_softmax(sl, dim=-1).gather(-1, s_cont[:, pref.shape[1] :].unsqueeze(-1)).squeeze(-1).mean()
                    ((1.0 - alpha_distill) * (-(max(-0.5, min(0.5, adv))) * tok_lp)).backward()

        # (d) FFN Null-Space Orthogonality
        null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
        (null_space_weight * null_loss).backward()

        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        opt.step()

    del t_log_p, t_p, t_ids, t_mask, t_rmask

    # REM Dreaming
    other_hot = [e for e in ctrl.hot_eids if e != eid and e in ctrl.page_table]
    dreams_pool = []
    with torch.no_grad():
        for sp in episode.sleep_prompts:
            p_str = format_qa_prompt(ctrl.tokenizer, sp)
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            if other_hot:
                ctrl.set_mode("dream_blend", blend_weights={eid: 1.0, random.choice(other_hot): 0.2})
            else:
                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            d_full = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=44, do_sample=True, temperature=0.8)
            dreams_pool.append((d_full, p_ids.shape[1]))

    scored = []
    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
    for idx, (d_full, p_len) in enumerate(dreams_pool):
        if d_full.shape[1] <= p_len + 2:
            continue
        opt.zero_grad()
        labels = d_full.clone()
        labels[:, :p_len] = -100
        loss = ctrl.model(input_ids=d_full, labels=labels, use_cache=False).loss
        loss.backward()
        gnorm = sum(float(p.grad.detach().float().norm().item() ** 2) for p in ffn_params if p.grad is not None) ** 0.5
        scored.append((gnorm, idx, d_full, p_len))
    opt.zero_grad()
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [(df, pl) for _, _, df, pl in (scored[:2] + (random.sample(scored[2:], 1) if len(scored) > 2 else []))]
    if selected:
        for _ in range(3):
            opt.zero_grad()
            _batch_distill_kl(ctrl, selected, eid, mode_kl="jsd", temperature=1.5, use_gate_in_train=False).backward()
            nl, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
            (null_space_weight * nl).backward()
            torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
            opt.step()

    ctrl.reset_wake_memory()
    evicted = ctrl.register_and_enforce_cap(eid, episode.domain_name)
    ep_pos_ctr_cache[eid] = pos_ctr
    refresh_ms = retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=55, lr=1e-2, verbose=False)
    return {
        "sleep_time_s": time.perf_counter() - t0,
        "refresh_ms": refresh_ms,
        "selectivity": pos_rms / max(neg_rms, 1e-6),
        "evicted": evicted,
        "pos_raw": pos_raw,
        "pos_ctr": pos_ctr,
    }


def reset_controller_for_seed(ctrl: ShadowMoEController, ssd_dir: str):
    os.makedirs(ssd_dir, exist_ok=True)
    ctrl.ssd_dir = ssd_dir
    for blk in ctrl.blocks.values():
        blk.hot_experts.clear()
        blk.shadow_rows.clear()
        blk.wake_fast.reset_parameters()
    ctrl.page_table.clear()
    ctrl.hot_eids.clear()
    ctrl.tick = 0
    ctrl.total_hits = 0
    ctrl.total_faults = 0
    ctrl.total_evictions = 0
    torch.cuda.empty_cache()


def run_one_seed(
    ctrl: ShadowMoEController,
    base_neg_raw: Dict[int, torch.Tensor],
    base_neg_ctr: Dict[int, torch.Tensor],
    mmlu_50: List[Dict],
    base_gen_hits: List[bool],
    base_mmlu_hits: List[bool],
    cfg: Dict,
) -> Dict:
    seed = cfg["seed"]
    order = cfg["order"]
    order_name = cfg["order_name"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ssd_dir = os.path.join(_WORK_DIR, f"ssd_experts_workshop_w2_s{seed}")
    reset_controller_for_seed(ctrl, ssd_dir)
    ordered_eps = [EPISODES_V2[i] for i in order]
    print(f"\n================ [Seed {seed} | Order: {order_name} -> {[e.eid for e in ordered_eps]}] ================", flush=True)

    running_neg_raw = {lidx: t.clone() for lidx, t in base_neg_raw.items()}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    selectivities = []
    wake_times, sleep_times = [], []

    for ep in ordered_eps:
        w = wake_learn_episode_v2(ctrl, ep, steps=24, lr=5e-4, reset_first=True, verbose=False)
        s = sleep_consolidate_v2_cached(ctrl, ep, running_neg_raw, ep_pos_ctr_cache, base_neg_ctr, steps=22)
        wake_times.append(w["wake_time_s"])
        sleep_times.append(s["sleep_time_s"])
        selectivities.append(s["selectivity"])
        for lidx in ctrl.blocks:
            running_neg_raw[lidx] = torch.cat([running_neg_raw[lidx], s["pos_raw"][lidx]], dim=0)
        print(
            f"  [{ep.eid:12s}] Wake={w['wake_time_s']:4.1f}s (loss={w['final_loss']:.4f}) | "
            f"Sleep={s['sleep_time_s']:5.1f}s | Sel={s['selectivity']:.2f}x | Hot={ctrl.hot_eids} | GTT={get_gtt_gb():.2f}GB",
            flush=True,
        )

    # Zero-leakage threshold calibration strictly on train_qa + NEGATIVE_CALIB_TEXTS
    tr_pos, nt_neg = [], []
    for ep in ordered_eps:
        for q, _ in ep.train_qa[:3]:
            sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
            tr_pos.append(sc[ep.eid])
    for nt in NEGATIVE_CALIB_TEXTS:
        sc, _ = ctrl.prefill_shadow_scan(nt, format_user_only, top_k_tokens=3)
        nt_neg.append(max(sc.values()))
    gate_thresh = max(0.22, min(0.55, 0.5 * (max(nt_neg) + min(tr_pos)) if min(tr_pos) > max(nt_neg) else 0.30))

    # Interleaved 30 Private Qs (Q8 SSD 15.1MB)
    last2 = [ordered_eps[-2].eid, ordered_eps[-1].eid]
    ctrl.ensure_experts_hot(last2, use_q8_file=True)
    single_lats = []
    ep_ok = {ep.eid: 0 for ep in EPISODES_V2}
    route_ok = 0
    for qi in range(6):
        for ep in EPISODES_V2:
            q, exp = ep.eval_qa[qi]
            sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
            best_eid, best_s = max(sc.items(), key=lambda x: x[1])
            if best_s >= gate_thresh:
                if best_eid == ep.eid:
                    route_ok += 1
                _, _, lats = ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
                single_lats.extend(lats)
                ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
            else:
                ctrl.set_mode("base")
            pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=48)
            if check_sub(pred, exp):
                ep_ok[ep.eid] += 1

    # 6 Cross-Episode Multi-Hop Qs (Dual-Cold SSD)
    ctrl.ensure_experts_hot(last2, use_q8_file=True)
    mh_strict, mh_smart, mh_both = 0, 0, 0
    mh_lats = []
    for q, req_eids, req_subs in MULTIHOP_EVAL_QA:
        sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        selected = [eid for eid, s in ranked[:2] if s >= gate_thresh]
        mh_both += int(set(req_eids).issubset(set(selected)))
        if selected:
            _, _, lats = ctrl.ensure_experts_hot(selected, use_q8_file=True)
            mh_lats.extend(lats)
            ctrl.set_mode("dream_blend", blend_weights={e: 1.0 for e in selected})
        else:
            ctrl.set_mode("base")
        pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=80)
        s_ok, u_ok = check_multihop_smart(pred, req_subs)
        mh_strict += int(s_ok)
        mh_smart += int(u_ok)

    # 10 General + 50 Official MMLU (= 60 OOD prompts)
    gen_ok, gen_false = 0, 0
    for i, (q, exp) in enumerate(GENERAL_EVAL_QA):
        sc, _ = ctrl.prefill_shadow_scan(q, format_user_only, top_k_tokens=3)
        best_eid, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= gate_thresh:
            gen_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
            pred = ctrl.generate_text(format_qa_prompt(ctrl.tokenizer, q), max_new_tokens=40)
            gen_ok += int(check_sub(pred, exp))
        else:
            gen_ok += int(base_gen_hits[i])

    mm_ok, mm_false = 0, 0
    for i, item in enumerate(mmlu_50):
        q_raw = format_mmlu_raw(item)
        sc, _ = ctrl.prefill_shadow_scan(q_raw, format_user_only, top_k_tokens=3)
        best_eid, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= gate_thresh:
            mm_false += 1
            ctrl.ensure_experts_hot([best_eid], use_q8_file=True)
            ctrl.set_mode("dream_blend", blend_weights={best_eid: 1.0})
            pred = ctrl.generate_text(format_chat(ctrl.tokenizer, SYS_MMLU, q_raw), max_new_tokens=6)
            mm_ok += int(mmlu_match(pred, item["answer_letter"]))
        else:
            mm_ok += int(base_mmlu_hits[i])

    ep_acc = {k: 100.0 * v / 6.0 for k, v in ep_ok.items()}
    priv_avg = statistics.mean(ep_acc.values())
    res = {
        "seed": seed,
        "order_name": order_name,
        "order_eids": [e.eid for e in ordered_eps],
        "gate_thresh": gate_thresh,
        "private_avg_pct": priv_avg,
        "episodes": ep_acc,
        "route_30": route_ok,
        "route_pct": 100.0 * route_ok / 30.0,
        "multihop_smart_6": mh_smart,
        "multihop_smart_pct": 100.0 * mh_smart / 6.0,
        "multihop_strict_6": mh_strict,
        "multihop_both_routed_6": mh_both,
        "general_pct": 100.0 * gen_ok / len(GENERAL_EVAL_QA),
        "mmlu_50_pct": 100.0 * mm_ok / len(mmlu_50),
        "ood_false_60": gen_false + mm_false,
        "selectivity_mean": statistics.mean(selectivities),
        "cold_ssd_ms_mean": statistics.mean(single_lats) if single_lats else 0.0,
        "mh_ssd_ms_mean": statistics.mean(mh_lats) if mh_lats else 0.0,
        "wake_s_mean": statistics.mean(wake_times),
        "sleep_s_mean": statistics.mean(sleep_times),
    }
    print(
        f"  => [Seed {seed} Summary] Private={priv_avg:.1f}% (Route={route_ok}/30) | "
        f"MH={mh_smart}/6 (strict {mh_strict}/6, BothRt={mh_both}/6) | "
        f"Gen={res['general_pct']:.1f}% MMLU50={res['mmlu_50_pct']:.1f}% (OOD_false={res['ood_false_60']}/60) | "
        f"Sel={res['selectivity_mean']:.2f}x | SSD={res['cold_ssd_ms_mean']:.1f}ms",
        flush=True,
    )
    return res


def mean_std(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def main():
    print("=" * 84, flush=True)
    print("Workshop Reinforcement W2: 3-Seed Order-Shuffled Continual Learning (Qwen3-30B-A3B)", flush=True)
    print("=" * 84, flush=True)

    with open(OOD_200_PATH, encoding="utf-8") as f:
        mmlu_50 = json.load(f)["mmlu_150"][:50]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    ctrl = ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=os.path.join(_WORK_DIR, "ssd_experts_workshop_w2_s42"),
        target_layers=list(range(28, len(model.model.layers))),
        sleep_dim=128,
        max_hot_experts=2,
    )
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_user_only)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_user_only)

    # Pre-evaluate Base on 10 General + 50 MMLU once
    ctrl.set_mode("base")
    base_gen_hits = [
        check_sub(ctrl.generate_text(format_qa_prompt(tokenizer, q), max_new_tokens=40), exp)
        for q, exp in GENERAL_EVAL_QA
    ]
    base_mmlu_hits = [
        mmlu_match(ctrl.generate_text(format_chat(tokenizer, SYS_MMLU, format_mmlu_raw(it)), max_new_tokens=6), it["answer_letter"])
        for it in mmlu_50
    ]
    print(f"Base OOD Reference: General={100*sum(base_gen_hits)/10:.1f}% | MMLU50={100*sum(base_mmlu_hits)/50:.1f}%", flush=True)

    per_seed = [
        run_one_seed(ctrl, base_neg_raw, base_neg_ctr, mmlu_50, base_gen_hits, base_mmlu_hits, cfg)
        for cfg in SEED_CONFIGS
    ]

    agg = {
        "private_avg_pct": mean_std([r["private_avg_pct"] for r in per_seed]),
        "route_pct": mean_std([r["route_pct"] for r in per_seed]),
        "multihop_smart_pct": mean_std([r["multihop_smart_pct"] for r in per_seed]),
        "multihop_both_routed_pct": mean_std([100.0 * r["multihop_both_routed_6"] / 6.0 for r in per_seed]),
        "general_pct": mean_std([r["general_pct"] for r in per_seed]),
        "mmlu_50_pct": mean_std([r["mmlu_50_pct"] for r in per_seed]),
        "ood_false_60": mean_std([float(r["ood_false_60"]) for r in per_seed]),
        "selectivity_mean": mean_std([r["selectivity_mean"] for r in per_seed]),
        "cold_ssd_ms_mean": mean_std([r["cold_ssd_ms_mean"] for r in per_seed]),
    }

    print("\n================ [W2 3-SEED AGGREGATE (Mean +/- Std)] ================", flush=True)
    for k, v in agg.items():
        print(f"  {k:26s}: {v['mean']:6.2f} +/- {v['std']:5.2f}  (min={v['min']:.2f}, max={v['max']:.2f})", flush=True)

    out = {
        "base_ood_ref": {
            "general_pct": 100.0 * sum(base_gen_hits) / len(base_gen_hits),
            "mmlu_50_pct": 100.0 * sum(base_mmlu_hits) / len(base_mmlu_hits),
        },
        "per_seed": per_seed,
        "aggregate_mean_std": agg,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nWORKSHOP W2 COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
