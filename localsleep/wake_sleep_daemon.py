"""
Autonomous Wake-Sleep v2 Daemon for LocalSleep Production Service.

Implements:
  - Episode synthesis from chat turns / manual teach requests
  - Idle monitoring & manual Sleep triggers (thread-safe via `ctrl.gpu_lock`)
  - Live Qwen4 Wake -> Decoupled NREM Sleep v2 (null_space_weight=24.0) -> REM Dreaming ->
    Synaptic Pruning -> Q8 SSD Persistence -> Retroactive Shadow-Row Refresh
  - Live Belief Revision (`revise_expert`), Forget/Archive (`forget_expert` -> `_archive/`),
    and 2 -> 1 Deep-Sleep Compaction (`compact_experts`)
"""

from __future__ import annotations

import os
import random
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from moe_sleep_engine import _batch_distill_kl, prepare_masked_batch, token_levenshtein
from moe_sleep_engine_v2 import (
    _ffn_null_space_loss,
    extract_raw_and_centered_tokens,
    retroactive_shadow_refresh,
)
from qwen4_adapter import format_qwen4_qa_pair, format_qwen4_qa_prompt, format_qwen4_user_only

if TYPE_CHECKING:
    from .runtime import ProductionQwen4Controller


@dataclass
class ProdEpisode:
    eid: str
    domain_name: str
    passage: str
    train_qa: List[Tuple[str, str]]
    sleep_prompts: List[str]


def _slugify(text: str, max_len: int = 18) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:max_len].strip("_") or "mem")


def synthesize_deterministic_qa(domain_name: str, user_text: str, assistant_text: str, fact_summary: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Build clean training Q&A pairs + self-replay prompts deterministically (zero LLM fragility)."""
    body = ((fact_summary or "").strip() or (user_text or "").strip())[:2400]
    sents = [s.strip() for s in re.split(r"(?<=[.!?。\n])\s+|\n+", body) if len(s.strip()) >= 8]
    qa: List[Tuple[str, str]] = [
        (f"What are the key facts and details about {domain_name}?", body),
    ]
    if len(body) <= 900:
        qa.append((f"Summarize what you know regarding {domain_name}.", body))
        if user_text and assistant_text and "?" in user_text:
            qa.append((user_text.strip(), assistant_text.strip()))
        elif user_text and len(user_text.strip()) >= 12:
            qa.append((f"Tell me the recorded specification or note about {domain_name}: {user_text[:60]}", body))
    elif user_text and assistant_text and "?" in user_text:
        qa.append((user_text.strip()[:200], assistant_text.strip()[:900]))

    # Sample up to 4 sentences spread evenly across start/mid/end of chunk so tail facts are never missed
    if sents:
        if len(sents) <= 4:
            picked = sents
        else:
            idxs = sorted({int(round(i * (len(sents) - 1) / 3)) for i in range(4)})
            picked = [sents[idx] for idx in idxs]
        for i, s in enumerate(picked):
            qa.append((f"Detail #{i + 1} regarding {domain_name}?", s[:500]))

    # Deduplicate by question text
    seen_q = set()
    clean_qa = []
    for q, a in qa:
        qk = q.lower()
        if qk not in seen_q and a:
            seen_q.add(qk)
            clean_qa.append((q, a))

    sleep_prompts = [
        f"Summarize all specifications, rules, and recorded facts about {domain_name}.",
        f"List every exact number, name, identifier, and configuration detail for {domain_name}.",
        f"Explain the complete details stored for {domain_name}.",
    ]
    return clean_qa[:6], sleep_prompts


def synthesize_episode_from_turn(
    ctrl: Optional["ProductionQwen4Controller"],
    user_text: str,
    assistant_text: str,
    domain_hint: str = "",
    fact_summary: str = "",
    qa_pairs: Optional[List[Tuple[str, str]]] = None,
) -> ProdEpisode:
    """Create a structured `ProdEpisode` ready for Wake + Sleep v2."""
    dom = (domain_hint or "").strip()
    if not dom:
        clean_u = re.sub(r"\s+", " ", (user_text or fact_summary or "Custom Memory")).strip()
        dom = clean_u[:48] + ("..." if len(clean_u) > 48 else "")

    passage = (fact_summary or "").strip()
    if not passage:
        if assistant_text and "?" in (user_text or ""):
            passage = f"{user_text.strip()}\n{assistant_text.strip()}"
        else:
            passage = (user_text or "").strip() or (assistant_text or "").strip()

    det_qa, sleep_prompts = synthesize_deterministic_qa(dom, user_text, assistant_text, passage)
    final_qa = list(qa_pairs) if qa_pairs else det_qa
    if len(final_qa) < 3 and ctrl is not None:
        # Optional quick self-study paraphrase augmentation on base model
        try:
            prompt = format_qwen4_qa_prompt(
                ctrl.tokenizer,
                "Generate 3 concise factual question-and-answer pairs covering EVERY specific detail in this note. "
                "Format strictly as:\nQ: ...\nA: ...\n\nNote:\n" + passage[:2400],
            )
            gen = ctrl.generate_base_text(prompt, max_new_tokens=220)
            parsed = re.findall(r"Q:\s*(.+?)\nA:\s*(.+?)(?=\nQ:|\Z)", gen, flags=re.DOTALL)
            for q, a in parsed[:4]:
                q, a = q.strip(), a.strip()
                if len(q) >= 8 and len(a) >= 3:
                    final_qa.append((q, a))
        except Exception:
            pass

    if not final_qa:
        final_qa = det_qa

    stamp = time.strftime("%m%d_%H%M")
    eid = f"ep_{stamp}_{_slugify(dom)}_{uuid.uuid4().hex[:4]}"
    return ProdEpisode(
        eid=eid,
        domain_name=dom,
        passage=passage,
        train_qa=final_qa[:7],
        sleep_prompts=sleep_prompts,
    )


@torch.no_grad()
def _generate_train_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 56,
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


def wake_learn_qwen4_prod(
    ctrl: "ProductionQwen4Controller",
    episode: ProdEpisode,
    steps: int = 16,
    lr: float = 5e-4,
    reset_first: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    if reset_first:
        ctrl.reset_wake_memory()
    ctrl.set_mode("wake_fast")
    ctrl.set_trainable_wake()
    optimizer = torch.optim.AdamW(ctrl.wake_parameters(), lr=lr, weight_decay=0.01)

    qa_pairs = [format_qwen4_qa_pair(ctrl.tokenizer, q, a) for q, a in episode.train_qa]
    passage_prompt = format_qwen4_qa_prompt(ctrl.tokenizer, f"Summarize {episode.domain_name}.")
    passage_full = passage_prompt + episode.passage[:2400] + ctrl.tokenizer.eos_token
    all_samples = qa_pairs + [(passage_prompt, passage_full)]
    input_ids, attn_mask, labels = prepare_masked_batch(ctrl.tokenizer, all_samples, ctrl.device)

    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    micro_bsz = 2 if (bsz * seq_len > 2400 and bsz > 2) else bsz

    last_loss = 0.0
    with torch.enable_grad():
        for step in range(steps):
            optimizer.zero_grad()
            if micro_bsz >= bsz:
                loss = ctrl.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False).loss
                loss.backward()
                last_loss = float(loss.item())
            else:
                acc_loss = 0.0
                for mb0 in range(0, bsz, micro_bsz):
                    mb1 = min(bsz, mb0 + micro_bsz)
                    scale = (mb1 - mb0) / float(bsz)
                    mb_loss = ctrl.model(
                        input_ids=input_ids[mb0:mb1],
                        attention_mask=attn_mask[mb0:mb1],
                        labels=labels[mb0:mb1],
                        use_cache=False,
                    ).loss
                    (mb_loss * scale).backward()
                    acc_loss += float(mb_loss.item()) * scale
                last_loss = acc_loss
            torch.nn.utils.clip_grad_norm_(ctrl.wake_parameters(), 1.0)
            optimizer.step()
            if log_fn and (step == 0 or (step + 1) % 8 == 0 or step == steps - 1):
                log_fn(f"[Wake:{episode.eid}] step {step+1:02d}/{steps} | loss={last_loss:.4f}")
    return {"wake_time_s": time.perf_counter() - t0, "final_loss": last_loss}


def sleep_consolidate_qwen4_prod(
    ctrl: "ProductionQwen4Controller",
    episode: ProdEpisode,
    neg_raw_tokens: Dict[int, torch.Tensor],
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]],
    base_neg_ctr: Dict[int, torch.Tensor],
    steps: int = 18,
    lr_ffn: float = 5e-4,
    lam_onpolicy: float = 0.35,
    alpha_distill: float = 0.85,
    null_space_weight: float = 24.0,
    pinned: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Production Sleep v2 (`null_space_weight = 24.0` from Workshop W4 Hyper-Connection fix)
    + Q8/BF16 SSD persistence + Retroactive Shadow Refresh.
    """
    t0 = time.perf_counter()
    eid = episode.eid

    # 1. Extract positive tokens (`format_qwen4_user_only` matches Stage 1 scan)
    pos_texts = [episode.domain_name, episode.passage] + [q for q, _ in episode.train_qa] + episode.sleep_prompts
    pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_texts, format_qwen4_user_only)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}

    # 2. Teacher (`wake_fast`) self-replay
    ctrl.set_mode("wake_fast")
    replay_prompts = [format_qwen4_qa_prompt(ctrl.tokenizer, q) for q, _ in episode.train_qa] + [
        format_qwen4_qa_prompt(ctrl.tokenizer, sp) for sp in episode.sleep_prompts[:2]
    ]
    teacher_dreams: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = _generate_train_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=56, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))
    teacher_seqs_batch = [(full_ids, p_len) for _, full_ids, p_len in teacher_dreams if full_ids.shape[1] > p_len + 1]

    # Cache frozen Teacher distributions once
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

    with torch.no_grad():
        t_logits_cached = ctrl.model(input_ids=t_batch_ids, attention_mask=t_attn_mask, use_cache=False).logits[:, :-1, :]
        t_sel_cached = t_logits_cached[t_resp_mask].float()
        t_log_p_cached = F.log_softmax(t_sel_cached / 1.5, dim=-1)
        t_p_cached = t_log_p_cached.exp()
        del t_logits_cached, t_sel_cached

    # 3. Allocate new Sleep Expert (decoupled from Shadow Router during FFN training!)
    ctrl.allocate_sleep_expert(eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(eid, include_router=False)
    optimizer = torch.optim.AdamW(ffn_params, lr=lr_ffn, weight_decay=0.01)

    ema_reward = 0.5
    pos_rms, neg_rms = 0.0, 0.0

    with torch.enable_grad():
        for step in range(steps):
            optimizer.zero_grad()

            # (a) Off-policy GKD against pre-cached Teacher
            ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            s_logits_all = ctrl.model(input_ids=t_batch_ids, attention_mask=t_attn_mask, use_cache=False).logits[:, :-1, :]
            s_sel = s_logits_all[t_resp_mask].float()
            s_log_p = F.log_softmax(s_sel / 1.5, dim=-1)
            loss_off = (t_p_cached * (t_log_p_cached - s_log_p)).sum(dim=-1).mean()
            ((1.0 - lam_onpolicy) * alpha_distill * loss_off).backward()
            off_val = float(loss_off.item())

            # (b) On-policy Student GKD
            on_val = 0.0
            if step >= 2 and (step % 3 == 0):
                p_ids, _, p_len = teacher_dreams[step % len(teacher_dreams)]
                ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                with torch.no_grad():
                    s_full_ids = _generate_train_ids(
                        ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=36, do_sample=True, temperature=0.7
                    )
                loss_on = _batch_distill_kl(
                    ctrl, [(s_full_ids, p_len)], eid, mode_kl="reverse", temperature=1.5, use_gate_in_train=False
                )
                (lam_onpolicy * alpha_distill * loss_on).backward()
                on_val = float(loss_on.item())

            # (c) RL Learning-to-Imitate (LTI)
            step_r = 0.0
            if step >= 3 and (step % 3 == 1):
                p_ids, t_full_ids, p_len = random.choice(teacher_dreams)
                t_resp = t_full_ids[0, p_len:]
                if t_resp.numel() >= 4:
                    cut = random.randint(1, max(1, t_resp.numel() // 2))
                    prefix_ids = t_full_ids[:, : p_len + cut]
                    t_suffix_ids = t_resp[cut:].tolist()
                    ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
                    with torch.no_grad():
                        s_cont_full = _generate_train_ids(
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

            # (d) FFN Null-Space Orthogonality Loss (lambda=24.0)
            if null_space_weight > 0.0:
                null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=256)
                (null_space_weight * null_loss).backward()

            torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
            optimizer.step()

            if log_fn and (step == 0 or (step + 1) % 6 == 0 or step == steps - 1):
                sel = pos_rms / max(neg_rms, 1e-6)
                log_fn(
                    f"[Sleep-v2:{eid}] step {step+1:02d}/{steps} | off={off_val:.4f} on={on_val:.4f} "
                    f"lti={step_r:.3f} | sel={sel:.2f}x"
                )

        del t_log_p_cached, t_p_cached, t_batch_ids, t_attn_mask, t_resp_mask

        # 4. REM Dreaming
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
                d_full = _generate_train_ids(
                    ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=44, do_sample=True, temperature=0.8
                )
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

    # 5. Synaptic Pruning & Persist to SSD
    ctrl.reset_wake_memory()
    evicted = ctrl.register_and_enforce_cap(eid, episode.domain_name)

    # 6. Retroactive Shadow-Row Refresh across all active experts (sibling-aware for long docs)
    ep_pos_ctr_cache[eid] = pos_ctr
    with torch.enable_grad():
        refresh_ms = retroactive_shadow_refresh(
            ctrl,
            ep_pos_ctr_cache,
            base_neg_ctr,
            steps=55,
            lr=1e-2,
            verbose=False,
            domain_groups=ctrl.get_domain_groups(),
        )

    # 7. Persist metadata to SQLite + centroid
    entry = ctrl.page_table[eid]
    selectivity = pos_rms / max(neg_rms, 1e-6)
    flat_centroid = np.concatenate(
        [F.normalize(blk.shadow_rows[eid].proto.detach().float(), dim=-1).cpu().numpy() for blk in ctrl.blocks.values()]
    )
    ctrl.store.upsert_sleep_expert(
        eid=eid,
        domain_name=episode.domain_name,
        summary=episode.passage,
        facts=episode.train_qa,
        ssd_path_q8=entry.ssd_path_q8,
        ssd_path_bf16=entry.ssd_path_bf16,
        size_mb_q8=entry.size_mb_q8,
        size_mb_bf16=entry.size_mb_bf16,
        status=entry.status,
        selectivity_ratio=selectivity,
        centroid=flat_centroid,
        pinned=pinned,
    )
    ctrl.store.sync_page_table_stats(ctrl.page_table)

    elapsed = time.perf_counter() - t0
    if log_fn:
        log_fn(
            f"[Sleep-v2-Done:{eid}] {elapsed:.1f}s | Q8={entry.size_mb_q8:.1f}MB | "
            f"Sel={selectivity:.2f}x | Refresh={refresh_ms:.0f}ms | Evicted={evicted}"
        )
    return {
        "sleep_time_s": elapsed,
        "refresh_ms": refresh_ms,
        "selectivity_ratio": selectivity,
        "ssd_q8_mb": entry.size_mb_q8,
        "evicted": evicted,
        "pos_raw": pos_raw,
        "pos_ctr": pos_ctr,
    }


class IdleSleepDaemon:
    """Autonomous background Wake -> Sleep coordinator with full GUI & CLI controls."""

    def __init__(
        self,
        ctrl: "ProductionQwen4Controller",
        auto_sleep_enabled: bool = True,
        idle_sleep_minutes: int = 15,
        null_space_weight: float = 24.0,
    ):
        self.ctrl = ctrl
        self.store = ctrl.store
        self.auto_sleep_enabled = bool(auto_sleep_enabled)
        self.idle_sleep_minutes = max(1, int(idle_sleep_minutes))
        self.null_space_weight = float(null_space_weight)

        self.sleeping = False
        self.sleep_done: int = 0
        self.sleep_total: int = 0
        self.sleep_current_domain: str = ""
        self.last_activity_ts = time.time()
        self._state_lock = threading.Lock()
        self._log_lines: List[str] = ["Sleep 데몬 준비 완료."]
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._idle_loop, name="localsleep-idle-daemon", daemon=True)
        self._thread.start()

    def mark_activity(self):
        self.last_activity_ts = time.time()

    def idle_seconds(self) -> float:
        return max(0.0, time.time() - self.last_activity_ts)

    def append_log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with self._state_lock:
            self._log_lines.append(line)
            if len(self._log_lines) > 120:
                self._log_lines = self._log_lines[-120:]

    def log_tail(self) -> str:
        with self._state_lock:
            return "\n".join(self._log_lines[-40:])

    def update_config(self, auto_sleep_enabled: Optional[bool] = None, idle_sleep_minutes: Optional[int] = None):
        if auto_sleep_enabled is not None:
            self.auto_sleep_enabled = bool(auto_sleep_enabled)
        if idle_sleep_minutes is not None:
            self.idle_sleep_minutes = max(1, min(1440, int(idle_sleep_minutes)))
        self.append_log(
            f"Config updated: auto_sleep={self.auto_sleep_enabled}, idle_min={self.idle_sleep_minutes}"
        )

    def _idle_loop(self):
        while not self._stop_ev.wait(timeout=5.0):
            if not self.auto_sleep_enabled or self.sleeping or not self.ctrl.ready:
                continue
            if self.idle_seconds() < self.idle_sleep_minutes * 60:
                continue
            pending = self.store.list_wake_episodes(status="PENDING", limit=10)
            if pending:
                self.trigger_sleep(trigger_mode="idle_auto", async_run=False)

    def trigger_sleep(self, trigger_mode: str = "manual", async_run: bool = True) -> bool:
        with self._state_lock:
            if self.sleeping:
                return False
            self.sleeping = True

        if async_run:
            t = threading.Thread(target=self._run_pending_sleep, args=(trigger_mode,), daemon=True)
            t.start()
            return True
        self._run_pending_sleep(trigger_mode)
        return True

    def _run_pending_sleep(self, trigger_mode: str):
        run_id = self.store.start_sleep_run(trigger_mode)
        processed = 0
        created = 0
        sels = []
        try:
            init_pending = self.store.count_pending_wake()
            if init_pending == 0:
                self.append_log("대기 중인 Wake 기억이 없어 Sleep을 건너뜁니다.")
                self.store.finish_sleep_run(run_id, "COMPLETED", 0, 0, 0, {"note": "empty_pending"}, self.log_tail())
                return

            self.sleep_done = 0
            self.sleep_total = init_pending
            self.append_log(f"Sleep 시작 ({trigger_mode}): {init_pending}건 처리 예정...")

            while not self._stop_ev.is_set():
                batch = list(reversed(self.store.list_wake_episodes(status="PENDING", limit=64)))
                if not batch:
                    break
                rem_total = self.store.count_pending_wake()
                self.sleep_total = max(self.sleep_total, self.sleep_done + rem_total)

                for item in batch:
                    if self._stop_ev.is_set():
                        break
                    wid = item["id"]
                    cur_item = self.store.get_wake_episode(wid)
                    if not cur_item or cur_item.get("status") != "PENDING":
                        continue
                    self.sleep_current_domain = str(item.get("domain_hint") or "")
                    with self.ctrl.gpu_lock:
                        ep = synthesize_episode_from_turn(
                            self.ctrl,
                            user_text=item["user_text"],
                            assistant_text=item["assistant_text"],
                            domain_hint=item["domain_hint"],
                            fact_summary=item["fact_summary"],
                            qa_pairs=[tuple(x) for x in item.get("qa_pairs", []) if len(x) >= 2],
                        )
                        self.append_log(
                            f"[{self.sleep_done + 1}/{self.sleep_total}] Wake 학습 시작 -> {ep.eid} ({ep.domain_name})"
                        )
                        wake_learn_qwen4_prod(self.ctrl, ep, steps=16, lr=5e-4, reset_first=True, log_fn=self.append_log)

                        neg_raw = self.ctrl.get_running_neg_raw(exclude_domain=ep.domain_name)
                        res = sleep_consolidate_qwen4_prod(
                            self.ctrl,
                            ep,
                            neg_raw_tokens=neg_raw,
                            ep_pos_ctr_cache=self.ctrl.ep_pos_ctr_cache,
                            base_neg_ctr=self.ctrl.base_neg_ctr,
                            steps=18,
                            null_space_weight=self.null_space_weight,
                            log_fn=self.append_log,
                        )
                        self.ctrl.append_episode_raw_tokens(ep.eid, res["pos_raw"])
                        self.store.update_wake_status(wid, "CONSOLIDATED", target_eid=ep.eid)
                        self.ctrl.recalibrate_gate_threshold()
                        self.ctrl.save_shadow_state()
                        self.ctrl.set_mode("base")

                    sels.append(round(float(res["selectivity_ratio"]), 2))
                    processed += 1
                    created += 1
                    self.sleep_done = processed

            self.store.finish_sleep_run(
                run_id,
                "COMPLETED",
                processed,
                created,
                0,
                {"gate_thresh": round(self.ctrl.gate_thresh, 3), "selectivities": sels},
                self.log_tail(),
            )
            self.append_log(f"Sleep 완료: +{created} 전문가 응고, gate_thresh={self.ctrl.gate_thresh:.3f}")
        except Exception as exc:
            self.append_log(f"[ERROR] Sleep 실패: {exc}")
            self.store.finish_sleep_run(run_id, "FAILED", processed, created, 0, {"error": str(exc)}, self.log_tail())
        finally:
            self.ctrl.set_mode("base")
            with self._state_lock:
                self.sleeping = False
                self.sleep_done = 0
                self.sleep_total = 0
                self.sleep_current_domain = ""

    def revise_expert(self, eid: str, updated_text: str) -> Dict[str, Any]:
        """Belief Revision: archive prior files -> _archive/, re-consolidate into the same `eid`."""
        with self._state_lock:
            if self.sleeping:
                raise RuntimeError("Sleep 작업이 이미 진행 중입니다.")
            self.sleeping = True

        run_id = self.store.start_sleep_run(f"revise:{eid}")
        try:
            rec = self.store.get_sleep_expert(eid)
            if rec is None:
                raise KeyError(f"Unknown expert {eid}")
            dom = rec["domain_name"]
            was_pinned = bool(rec["pinned"])
            self.append_log(f"Belief Revision 시작: {eid} ({dom})")

            with self.ctrl.gpu_lock:
                # Zero-Deletion: copy existing .safetensors to _archive/ before overwriting
                stamp = int(time.time())
                for p in (rec.get("ssd_path_q8", ""), rec.get("ssd_path_bf16", "")):
                    if p and os.path.exists(p):
                        shutil.copy2(p, os.path.join(self.store.archive_dir, f"{stamp}_rev_{os.path.basename(p)}"))

                self.ctrl.remove_expert_from_memory(eid)

                ep = synthesize_episode_from_turn(
                    self.ctrl,
                    user_text=updated_text,
                    assistant_text="",
                    domain_hint=dom,
                    fact_summary=updated_text,
                )
                ep.eid = eid  # Keep original expert ID
                wake_learn_qwen4_prod(self.ctrl, ep, steps=16, lr=5e-4, reset_first=True, log_fn=self.append_log)
                res = sleep_consolidate_qwen4_prod(
                    self.ctrl,
                    ep,
                    neg_raw_tokens=self.ctrl.get_running_neg_raw(exclude_eid=eid, exclude_domain=dom),
                    ep_pos_ctr_cache=self.ctrl.ep_pos_ctr_cache,
                    base_neg_ctr=self.ctrl.base_neg_ctr,
                    steps=18,
                    null_space_weight=self.null_space_weight,
                    pinned=was_pinned,
                    log_fn=self.append_log,
                )
                self.ctrl.append_episode_raw_tokens(eid, res["pos_raw"])
                self.ctrl.recalibrate_gate_threshold()
                self.ctrl.save_shadow_state()
                self.ctrl.set_mode("base")

            self.store.finish_sleep_run(
                run_id,
                "COMPLETED",
                1,
                0,
                1,
                {"revised_eid": eid, "selectivity": round(float(res["selectivity_ratio"]), 2)},
                self.log_tail(),
            )
            self.append_log(f"Belief Revision 완료: {eid} (selectivity={res['selectivity_ratio']:.2f}x)")
            return {"status": "ok", "eid": eid, "selectivity_ratio": res["selectivity_ratio"]}
        except Exception as exc:
            self.append_log(f"[ERROR] Revise 실패: {exc}")
            self.store.finish_sleep_run(run_id, "FAILED", 0, 0, 0, {"error": str(exc)}, self.log_tail())
            raise
        finally:
            self.ctrl.set_mode("base")
            with self._state_lock:
                self.sleeping = False

    def forget_expert(self, eid: str) -> Dict[str, Any]:
        """Forget expert cleanly: archive files -> _archive/ (ZERO deletions!), unload from VRAM, refresh router."""
        with self.ctrl.gpu_lock:
            self.ctrl.remove_expert_from_memory(eid)
            moved = self.store.archive_expert_files(eid)
            if self.ctrl.ep_pos_ctr_cache:
                with torch.enable_grad():
                    retroactive_shadow_refresh(
                        self.ctrl,
                        self.ctrl.ep_pos_ctr_cache,
                        self.ctrl.base_neg_ctr,
                        steps=45,
                        lr=1e-2,
                        verbose=False,
                        domain_groups=self.ctrl.get_domain_groups(),
                    )
            self.ctrl.recalibrate_gate_threshold()
            self.ctrl.sync_active_slots_to_kernels([])
            self.ctrl.save_shadow_state()
            self.ctrl.set_mode("base")
        self.append_log(f"전문가 망각/아카이브 완료: {eid} -> {len(moved)}개 파일 _archive/ 이동")
        return {"status": "ok", "eid": eid, "archived_files": moved}

    def compact_experts(self, eid_a: str, eid_b: str) -> Dict[str, Any]:
        """Deep-Sleep Compaction: distill 2 Cold/Hot SSD experts -> 1 unified 15.1 MB Q8 expert & archive originals."""
        if eid_a == eid_b:
            raise ValueError("서로 다른 두 전문가를 선택해야 합니다.")
        with self._state_lock:
            if self.sleeping:
                raise RuntimeError("Sleep 작업이 이미 진행 중입니다.")
            self.sleeping = True

        run_id = self.store.start_sleep_run(f"compact:{eid_a}+{eid_b}")
        try:
            rec_a = self.store.get_sleep_expert(eid_a)
            rec_b = self.store.get_sleep_expert(eid_b)
            if not rec_a or not rec_b:
                raise KeyError("대상 전문가를 찾을 수 없습니다.")

            merged_domain = f"{rec_a['domain_name']} + {rec_b['domain_name']}"[:100]
            merged_summary = f"[{rec_a['domain_name']}]\n{rec_a['summary']}\n\n[{rec_b['domain_name']}]\n{rec_b['summary']}"
            merged_facts = (rec_a.get("facts") or []) + (rec_b.get("facts") or [])
            merged_eid = f"cmp_{time.strftime('%m%d_%H%M')}_{uuid.uuid4().hex[:4]}"
            was_pinned = bool(rec_a.get("pinned") or rec_b.get("pinned"))
            self.append_log(f"2->1 Deep-Sleep Compaction 시작: {eid_a} + {eid_b} -> {merged_eid}")

            replay_prompts = []
            for rec in (rec_a, rec_b):
                for qa in (rec.get("facts") or [])[:4]:
                    if isinstance(qa, (list, tuple)) and qa:
                        replay_prompts.append(format_qwen4_qa_prompt(self.ctrl.tokenizer, str(qa[0])))
                replay_prompts.append(format_qwen4_qa_prompt(self.ctrl.tokenizer, f"Summarize {rec['domain_name']}."))

            with self.ctrl.gpu_lock:
                self.ctrl.ensure_experts_hot([eid_a, eid_b], use_q8_file=True)

                pos_texts = [rec_a["domain_name"], rec_a["summary"], rec_b["domain_name"], rec_b["summary"]]
                pos_raw_m, pos_ctr_m = extract_raw_and_centered_tokens(self.ctrl, pos_texts, format_qwen4_user_only)
                init_protos = {lidx: F.normalize(t.float().mean(dim=0), dim=-1) for lidx, t in pos_ctr_m.items()}

                self.ctrl.set_mode("dream_blend", blend_weights={eid_a: 1.0, eid_b: 1.0})
                teacher_dreams = []
                with torch.no_grad():
                    for p_str in replay_prompts:
                        p_ids = self.ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
                            self.ctrl.device
                        )
                        full_ids = _generate_train_ids(
                            self.ctrl.model, self.ctrl.tokenizer, p_ids, max_new_tokens=56, do_sample=False
                        )
                        teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))

                self.ctrl.allocate_sleep_expert(merged_eid, init_protos=init_protos, init_bias=0.30)
                self.ctrl.set_trainable_sleep(merged_eid, train_router=False)
                ffn_params, _ = self.ctrl.sleep_expert_parameters(merged_eid, include_router=False)
                opt = torch.optim.AdamW(ffn_params, lr=5e-4, weight_decay=0.01)
                pad_id = (
                    self.ctrl.tokenizer.pad_token_id
                    if self.ctrl.tokenizer.pad_token_id is not None
                    else self.ctrl.tokenizer.eos_token_id
                )
                neg_raw = self.ctrl.get_running_neg_raw()
                pos_rms, neg_rms = 0.0, 0.0

                with torch.enable_grad():
                    for _ in range(18):
                        opt.zero_grad()
                        sub = teacher_dreams if len(teacher_dreams) <= 8 else random.sample(teacher_dreams, 8)
                        valid = [(seq, pl) for _, seq, pl in sub if seq.shape[1] > pl + 1]
                        if valid:
                            max_len = max(seq.shape[1] for seq, _ in valid)
                            bsz = len(valid)
                            batch_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.ctrl.device)
                            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.ctrl.device)
                            resp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=self.ctrl.device)
                            for i, (seq, pl) in enumerate(valid):
                                L = seq.shape[1]
                                batch_ids[i, :L] = seq[0]
                                attn_mask[i, :L] = 1
                                resp_mask[i, pl - 1 : L - 1] = True
                            self.ctrl.set_mode("dream_blend", blend_weights={eid_a: 1.0, eid_b: 1.0})
                            with torch.no_grad():
                                t_logits = self.ctrl.model(
                                    input_ids=batch_ids, attention_mask=attn_mask, use_cache=False
                                ).logits[:, :-1, :][resp_mask].float()
                            self.ctrl.set_mode("train_sleep", active_eid=merged_eid, use_gate_in_train=False)
                            s_logits = self.ctrl.model(
                                input_ids=batch_ids, attention_mask=attn_mask, use_cache=False
                            ).logits[:, :-1, :][resp_mask].float()
                            T = 1.5
                            t_lp = F.log_softmax(t_logits / T, dim=-1)
                            s_lp = F.log_softmax(s_logits / T, dim=-1)
                            kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean() * (T ** 2)
                            kl.backward()

                        null_loss, pos_rms, neg_rms = _ffn_null_space_loss(
                            self.ctrl, merged_eid, neg_raw, pos_raw_m, sample_k=220
                        )
                        (self.null_space_weight * null_loss).backward()
                        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
                        opt.step()

                # Archive originals -> _archive/ (ZERO deletion!), register compacted expert
                for old in (eid_a, eid_b):
                    self.ctrl.remove_expert_from_memory(old)
                    self.store.archive_expert_files(old)

                self.ctrl.register_and_enforce_cap(merged_eid, merged_domain)
                self.ctrl.ep_pos_ctr_cache[merged_eid] = pos_ctr_m
                self.ctrl.append_episode_raw_tokens(merged_eid, pos_raw_m)
                with torch.enable_grad():
                    retroactive_shadow_refresh(
                        self.ctrl,
                        self.ctrl.ep_pos_ctr_cache,
                        self.ctrl.base_neg_ctr,
                        steps=50,
                        lr=1e-2,
                        verbose=False,
                        domain_groups=self.ctrl.get_domain_groups(),
                    )

                entry = self.ctrl.page_table[merged_eid]
                sel = pos_rms / max(neg_rms, 1e-6)
                flat_centroid = np.concatenate(
                    [
                        F.normalize(blk.shadow_rows[merged_eid].proto.detach().float(), dim=-1).cpu().numpy()
                        for blk in self.ctrl.blocks.values()
                    ]
                )
                self.store.upsert_sleep_expert(
                    eid=merged_eid,
                    domain_name=merged_domain,
                    summary=merged_summary,
                    facts=merged_facts,
                    ssd_path_q8=entry.ssd_path_q8,
                    ssd_path_bf16=entry.ssd_path_bf16,
                    size_mb_q8=entry.size_mb_q8,
                    size_mb_bf16=entry.size_mb_bf16,
                    status=entry.status,
                    selectivity_ratio=sel,
                    centroid=flat_centroid,
                    pinned=was_pinned,
                )
                self.store.sync_page_table_stats(self.ctrl.page_table)
                self.ctrl.recalibrate_gate_threshold()
                self.ctrl.save_shadow_state()
                self.ctrl.set_mode("base")

            self.store.finish_sleep_run(
                run_id,
                "COMPLETED",
                2,
                1,
                0,
                {"compacted": [eid_a, eid_b], "merged_eid": merged_eid, "selectivity": round(sel, 2)},
                self.log_tail(),
            )
            self.append_log(f"2->1 압축 완료: {merged_eid} (Q8={entry.size_mb_q8:.1f}MB, Sel={sel:.2f}x)")
            return {"status": "ok", "merged_eid": merged_eid, "size_mb_q8": entry.size_mb_q8}
        except Exception as exc:
            self.append_log(f"[ERROR] Compaction 실패: {exc}")
            self.store.finish_sleep_run(run_id, "FAILED", 0, 0, 0, {"error": str(exc)}, self.log_tail())
            raise
        finally:
            self.ctrl.set_mode("base")
            with self._state_lock:
                self.sleeping = False
