"""
Qwen4-35B-A3B-FP8 Adapter for Shadow-Row Native MoE Sleep v2 (ROCm gfx1151).

Key Engineering Bridges:
1. ROCm Pure-PyTorch Block-FP8 Linear/Experts Patch:
   - Replaces Triton/DeepGEMM `finegrained_fp8.fp8_linear` with `_dequantize_fp8_weight` + `F.linear`
   - Keeps ALL 256 MoE experts + attention + 20.5B hashed N-gram `ple` table in 1-byte FP8 (~56GB total!)
   - Preserves 100% exact PyTorch autograd through `FP8LinearFunction` (backward uses `_dequantize_fp8_weight`)
2. Zero-Interference Hook on Qwen4 Hybrid Architecture:
   - Wraps `model.model.language_model.layers[20..39].mlp` (15 GatedDeltaNet linear_attn + 5 QSA indexed_attn)
   - Leaves Hyper-Connections (`attn_hyper_connection`, `mlp_hyper_connection`), Gated Shared Expert,
     256 FP8 Routed Experts, and 20.5B FP8 Hashed N-gram `ple` completely untouched!
   - Identical Sleep Expert size (`d=2048 -> d_sleep=128` across 20 layers = 15.1MB Q8 / 30.0MB BF16).
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.integrations.finegrained_fp8 as fp8mod
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

from shadow_moe import ShadowMoEController, ShadowSleepMoEBlock


def install_rocm_fp8_patch():
    """
    Patch `transformers.integrations.finegrained_fp8.fp8_linear` to run pure-PyTorch
    on-the-fly block-FP8 dequantization on AMD ROCm (gfx1151) without requiring NVIDIA
    DeepGEMM or CUDA/Triton FP8 kernels.
    """
    def _rocm_fp8_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: Optional[List[int]] = None,
        bias: Optional[torch.Tensor] = None,
        activation_scale: Optional[torch.Tensor] = None,
        allow_deepgemm: bool = True,
    ) -> torch.Tensor:
        w_deq = fp8mod._dequantize_fp8_weight(weight, weight_scale_inv, block_size, input.dtype)
        b = bias.to(input.dtype) if bias is not None else None
        return F.linear(input, w_deq, b)

    fp8mod.fp8_linear = _rocm_fp8_linear
    fp8mod.finegrained_fp8_linear = lambda inp, w, s, bs=None, b=None, asc=None: _rocm_fp8_linear(
        inp, w, s, bs, b, asc, False
    )


def format_qwen4_user_only(tokenizer, text: str) -> str:
    """Task-agnostic user-only template (reasoning off) for Shadow-Row Scan & Calibration."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def format_qwen4_qa_prompt(tokenizer, question: str) -> str:
    """Concise direct QA prompt for Qwen4 (no duplicated system block, reasoning off)."""
    return tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": f"Answer concisely and directly in one short sentence.\nQuestion: {question}",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def format_qwen4_qa_pair(tokenizer, question: str, answer: str) -> Tuple[str, str]:
    prompt = format_qwen4_qa_prompt(tokenizer, question)
    full = prompt + answer + tokenizer.eos_token
    return prompt, full


def format_qwen4_mmlu_prompt(tokenizer, question_text: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    "Reply with ONLY the single capital letter (A, B, C, or D) of the correct answer.\n\n"
                    + question_text
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_qwen4_fp8(model_path: str):
    """Load Qwen4-35B-A3B-FP8 on ROCm gfx1151 in native 1-byte FP8 (~56GB VRAM)."""
    install_rocm_fp8_patch()
    tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        low_cpu_mem_usage=True,
        use_kernels=False,
        experts_implementation="eager",
    )
    if hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation("eager")
    model.eval()
    # Force deterministic greedy generation settings
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.do_sample = False
    return model, tokenizer


class Qwen4ShadowMoEController(ShadowMoEController):
    """
    Subclass of ShadowMoEController adapted for Qwen4MoeForConditionalGeneration:
      - Hooks `model.model.language_model.layers[target_layers].mlp`
      - Reads `hidden_size` from `model.config.text_config`
      - Tracks `layer_types` (`linear_attention` vs `indexed_attention`) per hooked layer
      - Clean text-only `generate_text` with `add_special_tokens=False`
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        ssd_dir: str,
        target_layers: List[int],
        sleep_dim: int = 128,
        max_hot_experts: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.decoder_layers = model.model.language_model.layers
        self.device = next(self.decoder_layers[target_layers[0]].parameters()).device
        self.ssd_dir = ssd_dir
        os.makedirs(self.ssd_dir, exist_ok=True)

        self.target_layers = target_layers
        self.text_config = model.config.text_config
        self.hidden_dim = self.text_config.hidden_size
        self.sleep_dim = sleep_dim
        self.max_hot_experts = max_hot_experts
        self.base_is_q8 = True  # Native Fine-Grained Block-FP8 Base (1 byte/param)
        self.layer_types = {lidx: self.text_config.layer_types[lidx] for lidx in target_layers}

        # Freeze entire base model (including FP8 experts, linear/indexed attn, Hyper-Connections, N-gram ple)
        for p in self.model.parameters():
            p.requires_grad = False

        # Wrap upper target MoE blocks (`layers[20..39].mlp`)
        self.blocks: Dict[int, ShadowSleepMoEBlock] = {}
        for lidx in target_layers:
            layer = self.decoder_layers[lidx]
            wrapped = ShadowSleepMoEBlock(layer.mlp, lidx, self.hidden_dim, sleep_dim=sleep_dim)
            layer.mlp = wrapped
            self.blocks[lidx] = wrapped

        self.page_table = {}
        self.hot_eids = []
        self.tick = 0
        self.total_hits = 0
        self.total_faults = 0
        self.total_evictions = 0
        self.sys_prefix_len = 0

    @torch.no_grad()
    def prefill_shadow_scan_detailed(
        self, raw_question: str, format_fn, top_k_tokens: int = 3
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], float]:
        """
        Same single-pass Prefill Shadow Scan, additionally returning separate scores across:
          - overall_scores[eid]: all 20 target layers
          - linear_scores[eid]:  15 GatedDeltaNet `linear_attention` layers
          - indexed_scores[eid]: 5 QSA `indexed_attention` layers
        """
        self.set_mode("base", record_shadow=True)
        prompt = format_fn(self.tokenizer, raw_question)
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=256
        )
        input_ids = inputs["input_ids"].to(self.device)
        attn_mask = inputs["attention_mask"].to(self.device)
        sl = min(self.sys_prefix_len, input_ids.shape[1] - 2)
        labels = input_ids.clone()
        labels[:, :sl] = -100
        out = self.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
        prompt_nll = float(out.loss.item())

        all_sc: Dict[str, List[float]] = {eid: [] for eid in self.page_table.keys()}
        lin_sc: Dict[str, List[float]] = {eid: [] for eid in self.page_table.keys()}
        idx_sc: Dict[str, List[float]] = {eid: [] for eid in self.page_table.keys()}

        for lidx, blk in self.blocks.items():
            ltype = self.layer_types.get(lidx, "linear_attention")
            for eid, g_tensor in blk.last_shadow_gates.items():
                if eid in all_sc:
                    flat = g_tensor[0, sl:]
                    k = min(top_k_tokens, flat.numel())
                    topk_mean = float(torch.topk(flat, k=k).values.mean().item())
                    all_sc[eid].append(topk_mean)
                    if ltype == "linear_attention":
                        lin_sc[eid].append(topk_mean)
                    else:
                        idx_sc[eid].append(topk_mean)

        self.set_mode("base", record_shadow=False)
        agg_all = {eid: (sum(v) / max(len(v), 1)) for eid, v in all_sc.items()}
        agg_lin = {eid: (sum(v) / max(len(v), 1)) for eid, v in lin_sc.items()}
        agg_idx = {eid: (sum(v) / max(len(v), 1)) for eid, v in idx_sc.items()}
        return agg_all, agg_lin, agg_idx, prompt_nll

    @torch.no_grad()
    def generate_text(self, prompt_str: str, max_new_tokens: int = 48) -> str:
        enc = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        in_len = input_ids.shape[1]
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
