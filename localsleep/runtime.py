"""
Production Qwen4-35B-A3B-FP8 LocalSleep Controller (`ProductionQwen4Controller`).

Bridges:
  - `Qwen4ShadowMoEController` (Wake working memory + 20-layer Sleep Bank + ShadowRouterRows)
  - `qwen4_kernels` (ROCm Triton kernels + Sparse GQA Flash-Decoding + 0-recapture HIP CUDAGraph)
  - `MemoryStore` (SQLite Wake Buffer / Page Registry + NVMe SSD `.safetensors` + `_archive/`)
  - `shadow_state.pt` persistence across restarts (calibrated layer means, Shadow Router Rows,
    per-episode contrast/null-space buffers)
  - 1-Pass Prefill Shadow Scan (0 extra prefill on OOD queries; 15.1 MB Q8 NVMe cold paging
    via `posix_fadvise` on matched long-term memory queries)
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Avoid ROCm GTT multi-thread DMA races inside transformers' async weight materialization
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F

from moe_sleep_engine_v2 import extract_raw_and_centered_tokens
from qwen4_adapter import (
    Qwen4ShadowMoEController,
    format_qwen4_user_only,
    load_qwen4_fp8,
)
from shadow_moe import ShadowPageEntry
from .memory_store import MemoryStore, score_wake_candidate, split_long_text_into_chunks
from .qwen4_kernels import (
    Qwen4FastKernelState,
    Qwen4GraphRunner,
    install_qwen4_fast_kernels,
    mount_sleep_slots,
    set_sleep_slot_scales,
)


NEGATIVE_CALIB_TEXTS: List[str] = [
    "Explain the difference between a TCP connection and a UDP datagram in computer networking.",
    "Write a concise summary of how photosynthesis converts sunlight into chemical energy in plants.",
    "What are the three largest oceans on Earth sorted by surface area?",
    "Describe why quicksort usually runs faster in practice than heapsort on modern CPU caches.",
    "Convert 25 degrees Celsius into Kelvin and Fahrenheit.",
    "Summarize the causes of seasonal temperature changes on Earth due to axial tilt.",
    "Give an example of using Python asyncio.gather to wait on multiple coroutines concurrently.",
    "What is the time complexity of looking up a key in a balanced binary search tree?",
    "Explain briefly how virtual memory page tables map virtual addresses to physical frames.",
    "List three classic dishes from Italian cuisine and their main ingredients.",
    "How does PostgreSQL use a write-ahead log (WAL) to guarantee crash recovery?",
    "Compare stack allocation versus heap allocation in systems programming languages like Rust and C.",
    "한국의 사계절 특징과 장마철 기상 현상을 간단히 설명해 주세요.",
    "파이썬에서 딕셔너리와 리스트의 시간 복잡도 차이를 짧게 정리해 주세요.",
]

META_SKIP_RE = re.compile(
    r"(generate a (concise |short |brief )?title|title for this conversation|"
    r"summarize this conversation in \d+ words|<title>)",
    re.IGNORECASE,
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def read_gtt_used_gb() -> float:
    try:
        for path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")):
            with open(path, "r", encoding="utf-8") as f:
                return int(f.read().strip()) / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def _subsample_tokens(tensor: torch.Tensor, max_rows: int = 192) -> torch.Tensor:
    if tensor.shape[0] <= max_rows:
        return tensor.detach().to(torch.bfloat16)
    idx = torch.linspace(0, tensor.shape[0] - 1, steps=max_rows, device=tensor.device).long()
    return tensor.index_select(0, idx).detach().to(torch.bfloat16)


CHUNK_SUFFIX_RE = re.compile(r"\s*\[(?:Part\s*)?\d+/\d+\]\s*$", re.IGNORECASE)


def _domain_group(domain_name: str) -> str:
    """Normalize chunked sibling domain names (`Doc [Part 1/4]` -> `doc`) to prevent self-cancellation."""
    base = CHUNK_SUFFIX_RE.sub("", (domain_name or "").strip()).strip().lower()
    return base


def _strip_think(text: str) -> str:
    s = THINK_BLOCK_RE.sub("", text or "")
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    return s.strip()


def _normalize_reasoning_effort(
    reasoning_effort: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
) -> str:
    """
    Normalize thinking/reasoning effort to Qwen4 chat_template's strict set:
    ('off', 'low', 'high', 'xhigh').
    """
    if reasoning_effort is not None:
        val = str(reasoning_effort).strip().lower()
        if val in ("off", "none", "false", "0", "disabled", "no"):
            return "off"
        if val in ("low", "minimal", "min", "light"):
            return "low"
        if val in ("high", "medium", "med", "default", "true", "on"):
            return "high"
        if val in ("xhigh", "max", "maximum", "extra_high", "very_high"):
            return "xhigh"
    if enable_thinking is True:
        return "low"
    return "off"


class ProductionQwen4Controller(Qwen4ShadowMoEController):
    """Thread-safe production runtime driving Qwen4-35B-A3B-FP8 LocalSleep inference & Sleep v2."""

    def __init__(
        self,
        model_path: str,
        state_dir: str,
        max_cache_len: int = 4096,
        max_hot_experts: int = 2,
        sleep_dim: int = 128,
        target_layers: Optional[List[int]] = None,
    ):
        self.model_path = model_path
        self.state_dir = os.path.abspath(state_dir)
        self.max_cache_len = int(max_cache_len)
        self._sleep_dim_cfg = int(sleep_dim)
        self._max_hot_cfg = int(max_hot_experts)
        self._target_layers_cfg = list(target_layers) if target_layers is not None else list(range(20, 40))

        self.store = MemoryStore(self.state_dir)
        self.gpu_lock = threading.RLock()
        self.ready: bool = False
        self.initializing: bool = True
        self.init_error: Optional[str] = None

        self.kstate: Optional[Qwen4FastKernelState] = None
        self.runner: Optional[Qwen4GraphRunner] = None

        self.gate_thresh: float = 0.35
        self.ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
        self.ep_pos_raw_cache: Dict[str, Dict[int, torch.Tensor]] = {}
        self.base_neg_ctr: Dict[int, torch.Tensor] = {}
        self.base_neg_raw: Dict[int, torch.Tensor] = {}

        # Placeholders safe to inspect while `initializing=True`
        self.target_layers = list(self._target_layers_cfg)
        self.sleep_dim = self._sleep_dim_cfg
        self.max_hot_experts = self._max_hot_cfg
        self.ssd_dir = self.store.ssd_dir
        self.page_table: Dict[str, ShadowPageEntry] = {}
        self.hot_eids: List[str] = []
        self.blocks = {}
        self.tick = 0
        self.total_hits = 0
        self.total_faults = 0
        self.total_evictions = 0
        self.sys_prefix_len = 0

        # Live & Prometheus telemetry
        self.last_decode_tps: float = 0.0
        self.last_prefill_tps: float = 0.0
        self.kernel_mode: str = "Loading Qwen4-35B-A3B-FP8..."
        self.prom_requests_total: int = 0
        self.prom_active_requests: int = 0
        self.prom_busy_since: float = 0.0
        self.prom_prompt_tokens_total: int = 0
        self.prom_prompt_seconds_total: float = 0.0
        self.prom_tokens_predicted_total: int = 0
        self.prom_tokens_predicted_seconds_total: float = 0.0
        self.prom_last_kv_tokens: int = 0
        self._im_user_ids: List[int] = []
        self._think_start_id: int = -1
        self._think_end_id: int = -1

    def initialize(self):
        """Load FP8 weights, install ROCm Triton kernels, restore/calibrate shadow state, warmup HIP Graph."""
        try:
            with self.gpu_lock:
                self.initializing = True
                self.init_error = None
                self.kernel_mode = "Loading Qwen4-35B-A3B-FP8 (56 GB FP8)..."
                model, tokenizer = load_qwen4_fp8(self.model_path)

                Qwen4ShadowMoEController.__init__(
                    self,
                    model=model,
                    tokenizer=tokenizer,
                    ssd_dir=self.store.ssd_dir,
                    target_layers=self._target_layers_cfg,
                    sleep_dim=self._sleep_dim_cfg,
                    max_hot_experts=self._max_hot_cfg,
                )
                self._im_user_ids = self.tokenizer("<|im_start|>user\n", add_special_tokens=False)["input_ids"]
                ts_id = self.tokenizer.convert_tokens_to_ids("<think>")
                te_id = self.tokenizer.convert_tokens_to_ids("</think>")
                self._think_start_id = int(ts_id) if ts_id is not None and ts_id >= 0 else -1
                self._think_end_id = int(te_id) if te_id is not None and te_id >= 0 else -1

                self.kernel_mode = "Compiling ROCm Triton & SparseGQA kernels..."
                self.kstate = install_qwen4_fast_kernels(
                    self.model,
                    max_cache_len=self.max_cache_len,
                    sleep_dim=self.sleep_dim,
                )
                self.runner = Qwen4GraphRunner(
                    self.model,
                    self.tokenizer,
                    self.kstate,
                    max_cache_len=self.max_cache_len,
                )

                self._load_or_init_shadow_state()

                self.kernel_mode = "Capturing zero-recapture HIP CUDAGraph..."
                self.set_mode("sleep_slots")
                set_sleep_slot_scales(self.kstate, 0.0, 0.0)
                self.runner.warmup()
                self.set_mode("base")

                self.kernel_mode = f"Triton Block-FP8 + SparseGQA + HIP Graph (ctx={self.max_cache_len})"
                self.initializing = False
                self.ready = True
                print(
                    f"[LocalSleep] Ready! Active experts={len(self.page_table)}, "
                    f"ShadowRAM={self.shadow_router_ram_kb():.1f}KB, gate_thresh={self.gate_thresh:.3f}",
                    flush=True,
                )
        except Exception as exc:
            self.init_error = str(exc)
            self.initializing = False
            self.ready = False
            self.kernel_mode = f"Init Error: {exc}"
            print(f"[LocalSleep] FATAL initialize error: {exc}", flush=True)
            raise

    # -------------------------------------------------------------------------
    # Persistence & Shadow State Management
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def _load_or_init_shadow_state(self):
        self.init_sys_prefix_len(format_qwen4_user_only)
        ckpt_path = self.store.shadow_ckpt_path
        active_experts = {rec["eid"]: rec for rec in self.store.list_sleep_experts(include_archived=False)}

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.gate_thresh = float(ckpt.get("gate_thresh", 0.35))
            layer_means = ckpt.get("layer_means", {})
            for lidx, blk in self.blocks.items():
                if lidx in layer_means:
                    blk.layer_mean.copy_(layer_means[lidx].to(device=self.device, dtype=torch.float32))

            self.base_neg_raw = {
                int(lidx): t.to(device=self.device, dtype=torch.bfloat16)
                for lidx, t in ckpt.get("base_neg_raw", {}).items()
            }
            self.base_neg_ctr = {
                int(lidx): t.to(device=self.device, dtype=torch.bfloat16)
                for lidx, t in ckpt.get("base_neg_ctr", {}).items()
            }

            saved_pos_ctr = ckpt.get("ep_pos_ctr_cache", {})
            saved_pos_raw = ckpt.get("ep_pos_raw_cache", {})
            saved_rows = ckpt.get("shadow_rows", {})

            for eid, rec in active_experts.items():
                self.page_table[eid] = ShadowPageEntry(
                    eid=eid,
                    domain_name=rec["domain_name"],
                    status="COLD_SSD",
                    ssd_path_bf16=rec["ssd_path_bf16"],
                    size_mb_bf16=float(rec["size_mb_bf16"]),
                    ssd_path_q8=rec["ssd_path_q8"],
                    size_mb_q8=float(rec["size_mb_q8"]),
                    activity_score=float(rec.get("activity_score", 1.0)),
                    last_used_tick=0,
                    hit_count=int(rec.get("hit_count", 0)),
                    page_fault_count=int(rec.get("fault_count", 0)),
                    eviction_count=int(rec.get("eviction_count", 0)),
                    load_latencies_ms=([float(rec["last_cold_ms"])] if rec.get("last_cold_ms", 0.0) > 0 else []),
                )
                row_map = saved_rows.get(eid, {})
                for lidx, blk in self.blocks.items():
                    blk.create_sleep_expert(eid, init_proto=None, init_bias=0.30)
                    blk.evict_hot_expert(eid)  # Cold on boot; loaded lazily on page fault!
                    if lidx in row_map:
                        proto_t, bias_v = row_map[lidx]
                        blk.shadow_rows[eid].proto.copy_(proto_t.to(device=self.device, dtype=torch.float32))
                        blk.shadow_rows[eid].bias.fill_(float(bias_v))
                    for p in blk.shadow_rows[eid].parameters():
                        p.requires_grad = False

                if eid in saved_pos_ctr:
                    self.ep_pos_ctr_cache[eid] = {
                        int(lidx): t.to(device=self.device, dtype=torch.bfloat16)
                        for lidx, t in saved_pos_ctr[eid].items()
                    }
                if eid in saved_pos_raw:
                    self.ep_pos_raw_cache[eid] = {
                        int(lidx): t.to(device=self.device, dtype=torch.bfloat16)
                        for lidx, t in saved_pos_raw[eid].items()
                    }

            if not self.base_neg_raw or not self.base_neg_ctr:
                self.base_neg_raw, self.base_neg_ctr = extract_raw_and_centered_tokens(
                    self, NEGATIVE_CALIB_TEXTS, format_qwen4_user_only
                )
            self.store.sync_page_table_stats(self.page_table)
        else:
            self.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_qwen4_user_only)
            self.base_neg_raw, self.base_neg_ctr = extract_raw_and_centered_tokens(
                self, NEGATIVE_CALIB_TEXTS, format_qwen4_user_only
            )
            self.gate_thresh = 0.35
            self.save_shadow_state()

    @torch.no_grad()
    def save_shadow_state(self):
        ckpt = {
            "sys_prefix_len": int(self.sys_prefix_len),
            "gate_thresh": float(self.gate_thresh),
            "layer_means": {int(lidx): blk.layer_mean.detach().cpu() for lidx, blk in self.blocks.items()},
            "shadow_rows": {
                eid: {
                    int(lidx): (
                        blk.shadow_rows[eid].proto.detach().cpu(),
                        float(blk.shadow_rows[eid].bias.detach().item()),
                    )
                    for lidx, blk in self.blocks.items()
                    if eid in blk.shadow_rows
                }
                for eid in self.page_table.keys()
            },
            "base_neg_raw": {int(lidx): t.detach().cpu() for lidx, t in self.base_neg_raw.items()},
            "base_neg_ctr": {int(lidx): t.detach().cpu() for lidx, t in self.base_neg_ctr.items()},
            "ep_pos_ctr_cache": {
                eid: {int(lidx): t.detach().cpu() for lidx, t in d.items()}
                for eid, d in self.ep_pos_ctr_cache.items()
                if eid in self.page_table
            },
            "ep_pos_raw_cache": {
                eid: {int(lidx): t.detach().cpu() for lidx, t in d.items()}
                for eid, d in self.ep_pos_raw_cache.items()
                if eid in self.page_table
            },
        }
        tmp_path = self.store.shadow_ckpt_path + ".tmp"
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, self.store.shadow_ckpt_path)

    # -------------------------------------------------------------------------
    # Mode, Slot Synchronization, Eviction & Negative Calibration Helpers
    # -------------------------------------------------------------------------

    def set_mode(
        self,
        mode: str,
        active_eid: Optional[str] = None,
        allowed_eids: Optional[List[str]] = None,
        blend_weights: Optional[Dict[str, float]] = None,
        use_gate_in_train: bool = True,
        record_shadow: bool = False,
    ):
        super().set_mode(
            mode=mode,
            active_eid=active_eid,
            allowed_eids=allowed_eids,
            blend_weights=blend_weights,
            use_gate_in_train=use_gate_in_train,
            record_shadow=record_shadow,
        )
        if mode == "base" and self.kstate is not None:
            set_sleep_slot_scales(self.kstate, 0.0, 0.0)

    @torch.no_grad()
    def sync_active_slots_to_kernels(self, active_eids: List[str]):
        if self.kstate is None or not hasattr(self, "model"):
            return
        chosen = [e for e in active_eids if e in self.page_table][:2]
        slot_experts: List[Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]] = []
        for eid in chosen:
            layer_map = {}
            for lidx, blk in self.blocks.items():
                if eid in blk.hot_experts:
                    exp = blk.hot_experts[eid]
                    layer_map[lidx] = (exp.gate_up_proj.detach(), exp.down_proj.detach())
            slot_experts.append(layer_map if layer_map else None)
        while len(slot_experts) < 2:
            slot_experts.append(None)

        mount_sleep_slots(self.model, slot_experts, target_layers=self.target_layers)
        s0 = 1.0 if (len(chosen) >= 1 and slot_experts[0] is not None) else 0.0
        s1 = 1.0 if (len(chosen) >= 2 and slot_experts[1] is not None) else 0.0
        set_sleep_slot_scales(self.kstate, s0, s1)

    @torch.no_grad()
    def evict_lowest_activity(self, exclude_eids: Optional[set] = None) -> Optional[str]:
        exclude_eids = exclude_eids or set()
        pinned = self.store.list_pinned_eids()
        candidates = [
            e
            for e in self.hot_eids
            if e not in exclude_eids and e in self.page_table and e not in pinned
        ]
        if not candidates:
            # Fallback if pinned experts alone exceed cap
            candidates = [e for e in self.hot_eids if e not in exclude_eids and e in self.page_table]
        if not candidates:
            return None
        victim = min(
            candidates,
            key=lambda e: (self.page_table[e].activity_score, self.page_table[e].last_used_tick),
        )
        for blk in self.blocks.values():
            blk.evict_hot_expert(victim)
        self.hot_eids.remove(victim)
        self.page_table[victim].status = "COLD_SSD"
        self.page_table[victim].eviction_count += 1
        self.total_evictions += 1
        torch.cuda.empty_cache()
        return victim

    @torch.no_grad()
    def register_and_enforce_cap(self, eid: str, domain_name: str) -> List[str]:
        evicted = super().register_and_enforce_cap(eid, domain_name)
        self.sync_active_slots_to_kernels(self.hot_eids)
        return evicted

    @torch.no_grad()
    def ensure_experts_hot(self, eids: List[str], use_q8_file: bool = True) -> Tuple[int, int, List[float]]:
        hits, faults, latencies = super().ensure_experts_hot(eids, use_q8_file=use_q8_file)
        self.store.sync_page_table_stats(self.page_table)
        self.sync_active_slots_to_kernels(eids)
        return hits, faults, latencies

    @torch.no_grad()
    def append_episode_raw_tokens(self, eid: str, pos_raw: Dict[int, torch.Tensor]):
        self.ep_pos_raw_cache[eid] = {
            int(lidx): _subsample_tokens(t.to(device=self.device, dtype=torch.bfloat16), max_rows=192)
            for lidx, t in pos_raw.items()
        }

    def get_domain_groups(self) -> Dict[str, str]:
        return {
            eid: _domain_group(entry.domain_name)
            for eid, entry in self.page_table.items()
        }

    @torch.no_grad()
    def get_running_neg_raw(
        self,
        exclude_eid: Optional[str] = None,
        exclude_domain: Optional[str] = None,
    ) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        excl_grp = _domain_group(exclude_domain) if exclude_domain else (
            _domain_group(self.page_table[exclude_eid].domain_name)
            if (exclude_eid and exclude_eid in self.page_table)
            else ""
        )
        other_eids = [
            e
            for e in self.ep_pos_raw_cache.keys()
            if e != exclude_eid
            and e in self.page_table
            and (not excl_grp or _domain_group(self.page_table[e].domain_name) != excl_grp)
        ]
        for lidx in self.blocks.keys():
            parts = []
            if lidx in self.base_neg_raw:
                parts.append(self.base_neg_raw[lidx])
            for oe in other_eids[-12:]:
                t = self.ep_pos_raw_cache[oe].get(lidx)
                if t is not None:
                    parts.append(t)
            out[lidx] = torch.cat(parts, dim=0) if parts else torch.empty((0, self.hidden_dim), device=self.device, dtype=torch.bfloat16)
        return out

    @torch.no_grad()
    def remove_expert_from_memory(self, eid: str):
        if eid in self.hot_eids:
            self.hot_eids.remove(eid)
        for blk in self.blocks.values():
            blk.evict_hot_expert(eid)
            if eid in blk.shadow_rows:
                del blk.shadow_rows[eid]
        self.page_table.pop(eid, None)
        self.ep_pos_ctr_cache.pop(eid, None)
        self.ep_pos_raw_cache.pop(eid, None)
        self.sync_active_slots_to_kernels(self.hot_eids)

    @torch.no_grad()
    def recalibrate_gate_threshold(self):
        if not self.ep_pos_ctr_cache or not self.base_neg_ctr:
            self.gate_thresh = 0.35
            return

        pos_mins = []
        neg_maxs = []
        groups = self.get_domain_groups()
        for eid, pos_map in self.ep_pos_ctr_cache.items():
            if eid not in self.page_table:
                continue
            t_grp = groups.get(eid, "")
            pos_layers, neg_layers = [], []
            for lidx, blk in self.blocks.items():
                if eid not in blk.shadow_rows or lidx not in pos_map:
                    continue
                row = blk.shadow_rows[eid]
                g_pos = row(pos_map[lidx].float())
                k_p = max(1, min(3, g_pos.numel()))
                pos_layers.append(float(torch.topk(g_pos, k=k_p).values.mean().item()))

                neg_tensors = [self.base_neg_ctr[lidx]] + [
                    om[lidx]
                    for oe, om in self.ep_pos_ctr_cache.items()
                    if oe != eid
                    and oe in self.page_table
                    and lidx in om
                    and (not t_grp or groups.get(oe, "") != t_grp)
                ]
                g_neg = row(torch.cat(neg_tensors, dim=0).float())
                k_n = max(1, min(6, g_neg.numel()))
                neg_layers.append(float(torch.topk(g_neg, k=k_n).values.mean().item()))
            if pos_layers and neg_layers:
                pos_mins.append(sum(pos_layers) / len(pos_layers))
                neg_maxs.append(sum(neg_layers) / len(neg_layers))

        if pos_mins and neg_maxs:
            neg_hi = max(neg_maxs)
            pos_lo = min(pos_mins)
            # Balance short-query recall over long chunks while preserving wide margin above OOD negatives
            cal = max(neg_hi + 0.14, 0.35 * pos_lo + 0.65 * neg_hi)
            self.gate_thresh = float(max(0.28, min(0.45, cal)))
        else:
            self.gate_thresh = 0.35

    @torch.no_grad()
    def generate_base_text(self, prompt_str: str, max_new_tokens: int = 220) -> str:
        """Fast GPU-locked Base-only text synthesis using Qwen4GraphRunner."""
        if not hasattr(self, "tokenizer") or self.runner is None:
            return ""
        enc = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        in_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        with self.gpu_lock:
            self.set_mode("base")
            set_sleep_slot_scales(self.kstate, 0.0, 0.0)
            first_tok, _ = self.runner.prefill(in_ids, attn_mask, user_start_idx=0)
            out_ids = list(
                self.runner.stream_tokens(
                    first_tok,
                    seq_len=self.runner.cur_pos,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                )
            )
            self.runner.reset()
        return _strip_think(self.tokenizer.decode(out_ids, skip_special_tokens=True))

    # -------------------------------------------------------------------------
    # Production Chat Prompt Formatting + Streaming Execution
    # -------------------------------------------------------------------------

    def _find_last_user_span_start(self, token_ids: List[int]) -> int:
        pat = self._im_user_ids
        if not pat or len(token_ids) <= len(pat):
            return min(self.sys_prefix_len, max(0, len(token_ids) - 2))
        plen = len(pat)
        for i in range(len(token_ids) - plen, -1, -1):
            if token_ids[i : i + plen] == pat:
                return min(i + plen, max(0, len(token_ids) - 2))
        return min(self.sys_prefix_len, max(0, len(token_ids) - 2))

    def _apply_qwen4_template(self, msgs: List[Dict[str, str]], effort: str) -> str:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": (effort != "off"),
            "reasoning_effort": effort,
        }
        try:
            return self.tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
            return self.tokenizer.apply_chat_template(msgs, **kwargs)

    def _roll_chunk_into_wake(self, domain_hint: str, body: str, source: str = "context_overflow") -> Optional[str]:
        """Deduplicated capture of overflowed conversation turns/chunks into SQLite Wake Buffer."""
        clean_body = (body or "").strip()
        if len(clean_body) < 12:
            return None
        h12 = hashlib.sha1(clean_body.encode("utf-8")).hexdigest()[:12]
        reason = f"overflow:{h12}"
        if self.store.has_wake_by_reason(reason) is not None:
            return None
        return self.store.add_wake_episode(
            domain_hint=(domain_hint or "Conversation Overflow")[:120],
            user_text=clean_body,
            assistant_text="",
            fact_summary=clean_body,
            qa_pairs=[],
            source=source,
            surprise_nll=0.0,
            value_score=0.90,
            capture_reason=reason,
        )

    def _prepare_prompt(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: Optional[str],
        enable_thinking: Optional[bool],
        use_day0_bridge: bool,
        max_tokens: int = 2048,
        capture_overflow: bool = True,
    ) -> Tuple[str, str, int, str, int, List[str]]:
        """
        Format chat messages inside fixed 4K KV (`self.max_cache_len`), apply automatic
        Parametric Compaction rollover (evicting oldest turns or oversized prefixes into
        `wake_episodes` instead of silent truncation), inject optional Day-0 PENDING memory,
        and apply Qwen4's strict `(enable_thinking, reasoning_effort)` chat template.
        Returns `(prompt_str, last_user, day0_used, effort, overflow_rolled_turns, overflow_wake_ids)`.
        """
        effort = _normalize_reasoning_effort(reasoning_effort, enable_thinking)
        sys_msgs: List[Dict[str, str]] = []
        convo_msgs: List[Dict[str, str]] = []
        last_user = ""
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                content = str(content or "")
            if role == "assistant":
                content = _strip_think(content)
            elif role == "user":
                last_user = content
            if role == "system" and not convo_msgs:
                sys_msgs.append({"role": "system", "content": content})
            else:
                convo_msgs.append({"role": role, "content": content})

        # 4K-Fixed Parametric Compaction: reserve headroom for generation inside max_cache_len
        reserve_out = min(max(384, int(max_tokens)), 1600)
        prompt_budget = min(self.max_cache_len - 256, max(1600, self.max_cache_len - reserve_out))
        convo_budget = prompt_budget - (320 if use_day0_bridge else 0)

        def _count_tokens(s_m: List[Dict[str, str]], c_m: List[Dict[str, str]]) -> Tuple[str, int]:
            p = self._apply_qwen4_template(s_m + c_m, effort)
            n = len(self.tokenizer(p, add_special_tokens=False)["input_ids"])
            return p, n

        evicted_pairs: List[Tuple[str, str]] = []
        overflow_rolled_turns = 0
        overflow_wake_ids: List[str] = []

        if convo_msgs:
            _, tok_len = _count_tokens(sys_msgs, convo_msgs)
            while tok_len > convo_budget and len(convo_msgs) > 1:
                if len(convo_msgs) >= 3 and convo_msgs[0]["role"] == "user" and convo_msgs[1]["role"] == "assistant":
                    u_m = convo_msgs.pop(0)
                    a_m = convo_msgs.pop(0)
                    dom = re.sub(r"\s+", " ", u_m["content"]).strip()[:56] or "Overflow Turn"
                    turn_txt = f"User: {u_m['content'].strip()}\nAssistant: {a_m['content'].strip()}"
                    evicted_pairs.append((dom, turn_txt))
                    overflow_rolled_turns += 2
                else:
                    m0 = convo_msgs.pop(0)
                    dom = re.sub(r"\s+", " ", m0["content"]).strip()[:56] or f"Overflow {m0['role']}"
                    evicted_pairs.append((dom, f"{m0['role'].title()}: {m0['content'].strip()}"))
                    overflow_rolled_turns += 1
                _, tok_len = _count_tokens(sys_msgs, convo_msgs)

            # Single oversized user message: roll leading prefix chunks into Wake Buffer, keep tail + question
            if tok_len > convo_budget and len(convo_msgs) == 1 and convo_msgs[0]["role"] == "user":
                big_text = convo_msgs[0]["content"]
                keep_tail = 2400
                if len(big_text) > keep_tail + 400:
                    prefix_body = big_text[:-keep_tail].strip()
                    tail_body = big_text[-keep_tail:].strip()
                    prefix_chunks = split_long_text_into_chunks(prefix_body, max_chars=2200, overlap_chars=160)
                    for idx, ch in enumerate(prefix_chunks, start=1):
                        dom = f"Long Message Prefix [Part {idx}/{len(prefix_chunks)}]"
                        evicted_pairs.append((dom, ch))
                    overflow_rolled_turns += len(prefix_chunks)
                    convo_msgs[0]["content"] = (
                        f"[Earlier {len(prefix_body)} chars of this message were automatically rolled into "
                        f"LocalSleep memory ({len(prefix_chunks)} chunks).]\n\n" + tail_body
                    )
                    last_user = tail_body[-800:] if len(tail_body) > 800 else tail_body

        # Persist evicted turns/chunks BEFORE Day-0 lookup so they are recallable immediately on this turn!
        if capture_overflow and evicted_pairs:
            for dom, body in evicted_pairs:
                chunks = split_long_text_into_chunks(body, max_chars=2200, overlap_chars=160)
                total_c = len(chunks)
                for idx, ch in enumerate(chunks, start=1):
                    c_dom = f"{dom} [{idx}/{total_c}]" if total_c > 1 else dom
                    wid = self._roll_chunk_into_wake(c_dom, ch, source="context_overflow")
                    if wid:
                        overflow_wake_ids.append(wid)

        final_sys = [dict(m) for m in sys_msgs]
        day0_used = 0
        if use_day0_bridge and last_user:
            hits = self.store.search_pending_working_memory(last_user, top_k=3)
            if hits:
                day0_used = len(hits)
                mem_lines = "\n".join(
                    f"- [{h['domain_hint']}] {str(h['fact_summary'])[:850]}" for h in hits
                )
                sys_note = (
                    "[User's Personal Local Memory Buffer (Pre-Sleep)]\n"
                    "The user previously recorded these personal local notes in this assistant's memory:\n"
                    f"{mem_lines}\n"
                    "Answer the user's question directly and concisely using their recorded personal notes above."
                )
                if final_sys:
                    final_sys[0]["content"] = sys_note + "\n\n" + final_sys[0]["content"]
                else:
                    final_sys.insert(0, {"role": "system", "content": sys_note})

        prompt_str = self._apply_qwen4_template(final_sys + convo_msgs, effort)
        return prompt_str, last_user, day0_used, effort, overflow_rolled_turns, overflow_wake_ids

    def _collect_shadow_scores(self, user_span_start: int, top_k_tokens: int = 3) -> Dict[str, float]:
        if not self.page_table:
            return {}
        sc_map: Dict[str, List[float]] = {eid: [] for eid in self.page_table.keys()}
        for blk in self.blocks.values():
            for eid, g_tensor in blk.last_shadow_gates.items():
                if eid in sc_map:
                    sl = min(user_span_start, max(0, g_tensor.shape[1] - 1))
                    flat = g_tensor[0, sl:]
                    k = max(1, min(top_k_tokens, flat.numel()))
                    sc_map[eid].append(float(torch.topk(flat, k=k).values.mean().item()))
            blk.record_shadow = False
            blk.last_shadow_gates = {}
        return {eid: (sum(v) / max(len(v), 1)) for eid, v in sc_map.items() if v}

    def generate_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 0.9,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        capture_wake: bool = True,
        use_day0_bridge: bool = True,
        daemon: Optional[Any] = None,
        source: str = "chat",
    ) -> Iterator[Dict[str, Any]]:
        """
        Yields streaming dicts:
          - `{"type": "reasoning_delta", "text": "..."}` (Qwen4 `<think>` stream)
          - `{"type": "delta", "text": "..."}` (UTF-8 safe final answer tokens)
          - `{"type": "trace", "trace": {...}}`
          - `{"type": "error", "message": "..."}`
        """
        if not self.ready or self.runner is None or self.kstate is None:
            yield {"type": "error", "message": self.init_error or "Model is still loading"}
            return

        if daemon is not None:
            daemon.mark_activity()

        (
            prompt_str,
            last_user,
            day0_used,
            effort,
            overflow_rolled_turns,
            overflow_wake_ids,
        ) = self._prepare_prompt(
            messages=messages,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            use_day0_bridge=use_day0_bridge,
            max_tokens=max_tokens,
            capture_overflow=capture_wake,
        )
        if overflow_wake_ids and daemon is not None:
            daemon.append_log(
                f"4K 컨텍스트 롤오버: {overflow_rolled_turns}개 오래된 메시지 -> Wake 버퍼 {len(overflow_wake_ids)}건 기록"
            )

        enc = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        in_ids_cpu = enc["input_ids"][0].tolist()
        user_span_start = self._find_last_user_span_start(in_ids_cpu)

        in_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        prompt_tok_count = int(in_ids.shape[1])

        with self.gpu_lock:
            self.prom_active_requests += 1
            if self.prom_busy_since <= 0.0:
                self.prom_busy_since = time.time()
            try:
                t_pf0 = time.perf_counter()
                has_experts = len(self.page_table) > 0
                set_sleep_slot_scales(self.kstate, 0.0, 0.0)
                self.set_mode("base", record_shadow=has_experts)

                first_tok, prompt_nll = self.runner.prefill(in_ids, attn_mask, user_start_idx=user_span_start)
                max_prompt = self.max_cache_len - 16
                eff_user_start = max(0, user_span_start - max(0, prompt_tok_count - max_prompt))
                shadow_scores = self._collect_shadow_scores(eff_user_start, top_k_tokens=3) if has_experts else {}

                # Select top <= max_hot_experts above calibrated threshold
                ranked = sorted(
                    ((eid, sc) for eid, sc in shadow_scores.items() if sc >= self.gate_thresh),
                    key=lambda x: x[1],
                    reverse=True,
                )
                selected_eids = [eid for eid, _ in ranked[: self.max_hot_experts]]

                hits, faults, cold_ms = 0, 0, 0.0
                if not selected_eids:
                    route_mode = "base_ood"
                    self.set_mode("base")
                else:
                    route_mode = "sleep_active"
                    hits, faults, lats = self.ensure_experts_hot(selected_eids, use_q8_file=True)
                    cold_ms = float(sum(lats))
                    # Stage 2 Prefill with active Sleep Experts into StaticCache
                    self.set_mode("dream_blend", blend_weights={eid: 1.0 for eid in selected_eids})
                    first_tok, _ = self.runner.prefill(in_ids, attn_mask, user_start_idx=user_span_start)
                    self.set_mode("sleep_slots")
                    self.sync_active_slots_to_kernels(selected_eids)

                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - t_pf0
                if prefill_s > 1e-4:
                    self.last_prefill_tps = prompt_tok_count / prefill_s

                # Stream decode via zero-recapture HIP CUDAGraph with exact `</think>` token split
                in_thinking = (effort != "off")
                think_ids: List[int] = []
                ans_ids: List[int] = []
                prev_think = ""
                prev_ans = ""
                n_gen = 0
                t_dec0 = time.perf_counter()

                for tok_id in self.runner.stream_tokens(
                    first_tok,
                    seq_len=self.runner.cur_pos,
                    max_new_tokens=max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                ):
                    n_gen += 1
                    if self._think_start_id >= 0 and tok_id == self._think_start_id:
                        in_thinking = True
                        continue
                    if self._think_end_id >= 0 and tok_id == self._think_end_id:
                        if think_ids:
                            cur_t = self.tokenizer.decode(think_ids, skip_special_tokens=True)
                            if len(cur_t) > len(prev_think):
                                tdelta = cur_t[len(prev_think) :].replace("\ufffd", "")
                                if tdelta:
                                    prev_think = cur_t
                                    yield {"type": "reasoning_delta", "text": tdelta}
                        in_thinking = False
                        continue

                    if in_thinking:
                        think_ids.append(tok_id)
                        cur_t = self.tokenizer.decode(think_ids, skip_special_tokens=True)
                        if "\ufffd" in cur_t[len(prev_think) :]:
                            continue
                        tdelta = cur_t[len(prev_think) :]
                        if tdelta:
                            prev_think = cur_t
                            yield {"type": "reasoning_delta", "text": tdelta}
                    else:
                        ans_ids.append(tok_id)
                        cur_a = self.tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
                        if "\ufffd" in cur_a[len(prev_ans) :]:
                            continue
                        adelta = cur_a[len(prev_ans) :]
                        if adelta:
                            prev_ans = cur_a
                            yield {"type": "delta", "text": adelta}

                torch.cuda.synchronize()
                decode_s = max(1e-4, time.perf_counter() - t_dec0)
                finish_reason = self.runner.last_finish_reason

                if think_ids:
                    full_think = self.tokenizer.decode(think_ids, skip_special_tokens=True)
                    if len(full_think) > len(prev_think):
                        ttail = full_think[len(prev_think) :].replace("\ufffd", "")
                        if ttail:
                            yield {"type": "reasoning_delta", "text": ttail}
                full_ans = self.tokenizer.decode(ans_ids, skip_special_tokens=True).lstrip("\n")
                if len(full_ans) > len(prev_ans):
                    atail = full_ans[len(prev_ans) :].replace("\ufffd", "")
                    if atail:
                        yield {"type": "delta", "text": atail}

                decode_tps = (max(0, n_gen - 1) / decode_s) if n_gen > 1 else (n_gen / decode_s)
                self.last_decode_tps = float(decode_tps)

                self.prom_requests_total += 1
                self.prom_prompt_tokens_total += prompt_tok_count
                self.prom_prompt_seconds_total += prefill_s
                self.prom_tokens_predicted_total += n_gen
                self.prom_tokens_predicted_seconds_total += decode_s
                self.prom_last_kv_tokens = int(self.runner.cur_pos)

                self.set_mode("base")
            finally:
                self.prom_active_requests = max(0, self.prom_active_requests - 1)
                if self.prom_active_requests == 0:
                    self.prom_busy_since = 0.0

        # Wake Value-Gate Capture outside GPU lock (never capture OOD meta/title requests!)
        wake_captured = False
        wake_id = ""
        clean_reply = _strip_think(full_ans)
        if (
            capture_wake
            and last_user
            and not META_SKIP_RE.search(last_user)
            and route_mode == "base_ood"
        ):
            vscore, should_cap, reason = score_wake_candidate(last_user, clean_reply, prompt_nll)
            if should_cap:
                dom = re.sub(r"\s+", " ", last_user).strip()[:48]
                fact_sum = f"{last_user.strip()}\n→ {clean_reply[:300]}" if clean_reply else last_user.strip()
                wake_id = self.store.add_wake_episode(
                    domain_hint=dom,
                    user_text=last_user,
                    assistant_text=clean_reply,
                    fact_summary=fact_sum,
                    qa_pairs=[],
                    source=source,
                    surprise_nll=prompt_nll,
                    value_score=vscore,
                    capture_reason=reason,
                )
                wake_captured = True

        if daemon is not None:
            daemon.mark_activity()

        yield {
            "type": "trace",
            "trace": {
                "route_mode": route_mode,
                "selected_eids": selected_eids,
                "hits": hits,
                "faults": faults,
                "cold_ms": round(cold_ms, 2),
                "decode_tps": round(decode_tps, 2),
                "prefill_ms": round(prefill_s * 1000.0, 1),
                "prompt_tokens": prompt_tok_count,
                "completion_tokens": n_gen,
                "reasoning_tokens": len(think_ids),
                "answer_tokens": len(ans_ids),
                "reasoning_effort": effort,
                "finish_reason": finish_reason,
                "prompt_nll": round(prompt_nll, 3),
                "gate_thresh": round(self.gate_thresh, 3),
                "shadow_scores": {k: round(v, 4) for k, v in shadow_scores.items()},
                "wake_captured": wake_captured,
                "wake_id": wake_id,
                "day0_used": day0_used,
                "overflow_rolled_turns": overflow_rolled_turns,
                "overflow_wake_ids": overflow_wake_ids,
            },
        }
