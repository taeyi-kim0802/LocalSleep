"""
Sleep Engine (Batched ROCm-Optimized):
1. Wake Phase: Online fast adaptation of High-Frequency Working Memory (`fast_adapter`).
2. Sleep Stage 1 (Memory Consolidation):
   - Upward Distillation (Knowledge Seeding): On-policy GKD + RL Learning-to-Imitate (LTI)
     transferring knowledge from Teacher (Base + Fast Memory) -> Student (Base + New Slow Expert E_k).
   - Synaptic Pruning: Zero-reset `fast_adapter`.
   - OS-Style SSD Offloading: Persist E_k to NVMe SSD, register RAM Page Table keys, evict lowest-activity Hot expert.
3. Sleep Stage 2 (Dreaming):
   - Random Expert Selection during dream generation + Gradient-based Dream Filtering + KL-anchored refinement.
"""

import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from dataset_episodes import Episode, format_qa_pair, format_qa_prompt
from paged_lora_moe import SleepPagedModel


def token_levenshtein(a: List[int], b: List[int]) -> int:
    """Exact Levenshtein edit distance on token ID sequences (Eq. 4)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def prepare_masked_batch(
    tokenizer, pairs: List[Tuple[str, str]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad (prompt_str, full_str) pairs into (input_ids, attention_mask, labels)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs, p_lens = [], []
    for p_str, f_str in pairs:
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
        seqs.append(f_ids)
        p_lens.append(len(p_ids))
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (s, plen) in enumerate(zip(seqs, p_lens)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, plen:L] = torch.tensor(s[plen:L], dtype=torch.long)
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def wake_learn_episode(
    spm: SleepPagedModel,
    episode: Episode,
    steps: int = 24,
    lr: float = 4e-4,
    reset_first: bool = True,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Wake Phase: Rapidly absorb new episode into High-Frequency Working Memory (`fast_adapter`).
    """
    t0 = time.perf_counter()
    if reset_first:
        spm.reset_fast_memory()
    spm.set_mode("fast")
    spm.set_trainable_fast()

    optimizer = torch.optim.AdamW(spm.fast_parameters(), lr=lr, weight_decay=0.01)

    qa_pairs = [format_qa_pair(spm.tokenizer, q, a) for q, a in episode.train_qa]
    passage_prompt = format_qa_prompt(spm.tokenizer, f"Summarize {episode.domain_name}.")
    passage_full = passage_prompt + episode.passage + spm.tokenizer.eos_token
    all_samples = qa_pairs + [(passage_prompt, passage_full)]

    input_ids, attn_mask, labels = prepare_masked_batch(spm.tokenizer, all_samples, spm.device)

    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = spm.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(spm.fast_parameters(), 1.0)
        optimizer.step()
        val = float(loss.item())
        losses.append(val)
        if verbose and (step == 0 or (step + 1) % 8 == 0 or step == steps - 1):
            print(f"    [Wake:{episode.eid}] step {step+1:02d}/{steps} | loss={val:.4f}", flush=True)

    elapsed = time.perf_counter() - t0
    return {"wake_time_s": elapsed, "final_loss": losses[-1]}


@torch.no_grad()
def _generate_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 36,
    do_sample: bool = False,
    temperature: float = 0.7,
) -> torch.Tensor:
    kwargs = dict(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = 0.9
    return model.generate(**kwargs)


def _batch_distill_kl(
    spm: SleepPagedModel,
    seqs_and_plens: List[Tuple[torch.Tensor, int]],
    student_eid: str,
    mode_kl: str = "jsd",
    temperature: float = 1.5,
) -> torch.Tensor:
    """
    Batched token-level distillation divergence between Teacher (`mode='fast'`)
    and Student (`mode='slow_single'`, `student_eid`) over active response tokens only.
    """
    valid = [(seq, plen) for seq, plen in seqs_and_plens if seq.shape[1] > plen + 1]
    if not valid:
        return torch.tensor(0.0, device=spm.device, requires_grad=True)

    pad_id = spm.tokenizer.pad_token_id if spm.tokenizer.pad_token_id is not None else spm.tokenizer.eos_token_id
    max_len = max(seq.shape[1] for seq, _ in valid)
    bsz = len(valid)
    batch_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=spm.device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=spm.device)
    resp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=spm.device)

    for i, (seq, plen) in enumerate(valid):
        L = seq.shape[1]
        batch_ids[i, :L] = seq[0]
        attn_mask[i, :L] = 1
        resp_mask[i, plen - 1 : L - 1] = True

    # 1. Teacher logits (frozen, no grad)
    spm.set_mode("fast")
    with torch.no_grad():
        t_logits_all = spm.model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits[:, :-1, :]
        t_sel = t_logits_all[resp_mask].float()

    # 2. Student logits (grad flows ONLY to slow_A[student_eid], slow_B[student_eid])
    spm.set_mode("slow_single", eid=student_eid)
    s_logits_all = spm.model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits[:, :-1, :]
    s_sel = s_logits_all[resp_mask].float()

    t_log_p = F.log_softmax(t_sel / temperature, dim=-1)
    s_log_p = F.log_softmax(s_sel / temperature, dim=-1)
    t_p = t_log_p.exp()
    s_p = s_log_p.exp()

    if mode_kl == "forward":
        kl = (t_p * (t_log_p - s_log_p)).sum(dim=-1).mean()
    elif mode_kl == "reverse":
        kl = (s_p * (s_log_p - t_log_p)).sum(dim=-1).mean()
    else:
        m_p = 0.5 * (t_p + s_p)
        m_log_p = m_p.clamp(min=1e-12).log()
        kl = 0.5 * (t_p * (t_log_p - m_log_p)).sum(dim=-1).mean() + 0.5 * (s_p * (s_log_p - m_log_p)).sum(dim=-1).mean()

    return kl * (temperature ** 2)


def sleep_consolidate_episode(
    spm: SleepPagedModel,
    episode: Episode,
    steps: int = 24,
    lr: float = 5e-4,
    lam_onpolicy: float = 0.35,
    alpha_distill: float = 0.85,
    gamma_sem: float = 0.5,
    use_lti: bool = True,
    use_dreaming: bool = True,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Sleep Stage 1 + Stage 2:
    - Stage 1 (Memory Consolidation / Knowledge Seeding):
      1) Teacher (`mode='fast'`) generates self-replay dataset D_T without seeing ground-truth answers.
      2) Unlock new Slow Expert E_k (`episode.eid`); freeze ALL other weights.
      3) Optimize E_k via Batched On-Policy GKD (Teacher + Student rollouts) + RL Learning-to-Imitate (LTI).
      4) Stage 2 (Dreaming): Random Expert Selection + Gradient-based Dream Filtering + KL-anchored refinement.
      5) Synaptic Pruning: zero-reset `fast_adapter`.
      6) OS SSD Offloading: Persist E_k to NVMe SSD, register RAM Page Table keys, evict lowest-activity Hot expert.
    """
    t0 = time.perf_counter()
    eid = episode.eid

    # 1. Generate Teacher replay dreams D_T (strictly from Teacher's memory, NO ground-truth answers!)
    spm.set_mode("fast")
    replay_prompts = [format_qa_prompt(spm.tokenizer, q) for q, _ in episode.train_qa] + [
        format_qa_prompt(spm.tokenizer, sp) for sp in episode.sleep_prompts[:2]
    ]
    teacher_dreams: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = spm.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(spm.device)
            full_ids = _generate_ids(spm.model, spm.tokenizer, p_ids, max_new_tokens=44, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))

    teacher_seqs_batch = [(full_ids, p_len) for _, full_ids, p_len in teacher_dreams]

    # 2. Unlock fresh Slow Expert E_k & freeze everything else
    spm.allocate_slow_expert(eid)
    spm.set_trainable_slow(eid)
    optimizer = torch.optim.AdamW(spm.slow_parameters(eid), lr=lr, weight_decay=0.01)

    ema_reward = 0.5
    gkd_losses, lti_rewards = [], []

    # 3. Knowledge Seeding optimization loop (On-policy GKD + LTI)
    for step in range(steps):
        optimizer.zero_grad()

        # --- (a) Batched Off-policy GKD on all Teacher replay dreams ---
        loss_off = _batch_distill_kl(spm, teacher_seqs_batch, eid, mode_kl="forward", temperature=1.5)
        ((1.0 - lam_onpolicy) * alpha_distill * loss_off).backward()
        off_val = float(loss_off.item())

        # --- (b) On-policy GKD on Student's own rollout (1 prompt/step after warm-up step 2) ---
        on_val = 0.0
        if step >= 2:
            p_ids, _, p_len = teacher_dreams[step % len(teacher_dreams)]
            spm.set_mode("slow_single", eid=eid)
            with torch.no_grad():
                s_full_ids = _generate_ids(spm.model, spm.tokenizer, p_ids, max_new_tokens=28, do_sample=True, temperature=0.7)
            loss_on = _batch_distill_kl(spm, [(s_full_ids, p_len)], eid, mode_kl="reverse", temperature=1.5)
            (lam_onpolicy * alpha_distill * loss_on).backward()
            on_val = float(loss_on.item())

        # --- (c) RL Learning-to-Imitate (LTI, Eq. 3 & Eq. 4) ---
        step_reward = 0.0
        if use_lti and step >= 3 and (step % 2 == 1):
            p_ids, t_full_ids, p_len = random.choice(teacher_dreams)
            t_resp = t_full_ids[0, p_len:]
            if t_resp.numel() >= 4:
                cut = random.randint(1, max(1, t_resp.numel() // 2))
                prefix_ids = t_full_ids[:, : p_len + cut]
                t_suffix_ids = t_resp[cut:].tolist()
                t_suffix_text = spm.tokenizer.decode(t_suffix_ids, skip_special_tokens=True).strip()

                spm.set_mode("slow_single", eid=eid)
                with torch.no_grad():
                    s_cont_full = _generate_ids(
                        spm.model,
                        spm.tokenizer,
                        prefix_ids,
                        max_new_tokens=min(28, len(t_suffix_ids) + 6),
                        do_sample=True,
                        temperature=0.7,
                    )
                s_suffix_ids = s_cont_full[0, prefix_ids.shape[1] :].tolist()
                s_suffix_text = spm.tokenizer.decode(s_suffix_ids, skip_special_tokens=True).strip()

                # Absolute Levenshtein reward (Eq. 4)
                dist = token_levenshtein(s_suffix_ids, t_suffix_ids)
                denom = max(len(s_suffix_ids), len(t_suffix_ids), 1)
                z0 = int(0.85 * denom)
                r_abs = (1.0 - dist / denom) if dist <= z0 else 0.0

                # Semantic similarity reward via frozen Base hidden state (Eq. 3)
                if t_suffix_text and s_suffix_text:
                    v_t = spm.encode_text(t_suffix_text).float()
                    v_s = spm.encode_text(s_suffix_text).float()
                    cos_sim = float(torch.dot(v_t, v_s).item())
                    r_sem = max(0.0, min(1.0, (cos_sim - 0.5) / 0.5))
                else:
                    r_sem = 0.0

                reward = gamma_sem * r_sem + (1.0 - gamma_sem) * r_abs
                adv = reward - ema_reward
                ema_reward = 0.85 * ema_reward + 0.15 * reward
                step_reward = reward
                lti_rewards.append(reward)

                if s_cont_full.shape[1] > prefix_ids.shape[1] + 1 and abs(adv) > 1e-4:
                    spm.set_mode("slow_single", eid=eid)
                    s_logits = spm.model(input_ids=s_cont_full, use_cache=False).logits[:, prefix_ids.shape[1] - 1 : -1, :].float()
                    s_log_probs = F.log_softmax(s_logits, dim=-1)
                    target_toks = s_cont_full[:, prefix_ids.shape[1] :]
                    tok_lp = s_log_probs.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1).mean()
                    lti_loss = -(max(-0.5, min(0.5, adv))) * tok_lp
                    ((1.0 - alpha_distill) * lti_loss).backward()

        torch.nn.utils.clip_grad_norm_(spm.slow_parameters(eid), 1.0)
        optimizer.step()
        gkd_losses.append(off_val + on_val)

        if verbose and (step == 0 or (step + 1) % 8 == 0 or step == steps - 1):
            print(
                f"    [Sleep-Consolidate:{eid}] step {step+1:02d}/{steps} | "
                f"gkd_off={off_val:.4f} gkd_on={on_val:.4f} lti_r={step_reward:.3f}",
                flush=True,
            )

    # 4. Stage 2: Dreaming (Random Expert Selection + Gradient-Based Filtering + Teacher-Anchored Refine)
    dream_stats = {"dreams_generated": 0, "dreams_selected": 0}
    if use_dreaming:
        other_hot = [e for e in spm.hot_eids if e != eid and e in spm.page_table]
        dreams_pool: List[Tuple[torch.Tensor, int]] = []
        with torch.no_grad():
            for sp in episode.sleep_prompts:
                p_str = format_qa_prompt(spm.tokenizer, sp)
                p_ids = spm.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(spm.device)
                if other_hot:
                    rand_eid = random.choice(other_hot)
                    spm.set_mode("slow_routed", routed_weights={eid: 1.0, rand_eid: 0.15})
                else:
                    spm.set_mode("slow_single", eid=eid)
                d_full = _generate_ids(spm.model, spm.tokenizer, p_ids, max_new_tokens=40, do_sample=True, temperature=0.8)
                dreams_pool.append((d_full, p_ids.shape[1]))

        # Gradient-based Dream Importance Scoring (§3.4)
        scored_dreams = []
        spm.set_mode("slow_single", eid=eid)
        for idx, (d_full, p_len) in enumerate(dreams_pool):
            if d_full.shape[1] <= p_len + 2:
                continue
            optimizer.zero_grad()
            labels = d_full.clone()
            labels[:, :p_len] = -100
            loss = spm.model(input_ids=d_full, labels=labels, use_cache=False).loss
            loss.backward()
            grad_norm = 0.0
            for p in spm.slow_parameters(eid):
                if p.grad is not None:
                    grad_norm += float(p.grad.detach().float().norm().item() ** 2)
            scored_dreams.append((grad_norm ** 0.5, idx, d_full, p_len))
        optimizer.zero_grad()

        scored_dreams.sort(key=lambda x: x[0], reverse=True)
        top_k = scored_dreams[:2]
        rest = scored_dreams[2:]
        rand_b = random.sample(rest, k=min(1, len(rest))) if rest else []
        selected = [(d_full, p_len) for _, _, d_full, p_len in (top_k + rand_b)]
        dream_stats = {"dreams_generated": len(dreams_pool), "dreams_selected": len(selected)}

        # Refine E_k on selected dreams anchored by Teacher logits (batched!)
        if selected:
            for _ in range(3):
                optimizer.zero_grad()
                d_loss = _batch_distill_kl(spm, selected, eid, mode_kl="jsd", temperature=1.5)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(spm.slow_parameters(eid), 1.0)
                optimizer.step()

    # 5. Synaptic Pruning: Wipe Wake fast memory completely!
    spm.reset_fast_memory()
    for p in spm.slow_parameters(eid):
        p.requires_grad = False

    # 6. Persist to NVMe SSD, index tiny key vectors in RAM Page Table, and evict cold Hot expert(s)
    key_texts = [episode.domain_name, episode.passage] + [q for q, _ in episode.train_qa]
    hot_before = list(spm.hot_eids)
    spm.register_consolidated_expert(eid, episode.domain_name, key_texts)
    hot_after = list(spm.hot_eids)
    evicted = [e for e in hot_before if e not in hot_after]

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"    [Sleep-Done:{eid}] {elapsed:.1f}s | SSD={spm.page_table[eid].size_mb:.1f}MB | "
            f"Hot={hot_after} | Evicted->SSD={evicted} | "
            f"Dreams={dream_stats['dreams_selected']}/{dream_stats['dreams_generated']}",
            flush=True,
        )

    return {
        "sleep_time_s": elapsed,
        "final_gkd": gkd_losses[-1] if gkd_losses else 0.0,
        "mean_lti_reward": sum(lti_rewards) / max(len(lti_rewards), 1),
        "ssd_size_mb": spm.page_table[eid].size_mb,
        "evicted": evicted,
    }
