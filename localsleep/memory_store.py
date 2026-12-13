"""
Persistent SQLite + NVMe SSD Page Store for LocalSleep Production Runtime.

Manages:
  1. Wake Episodic Buffer (`wake_episodes`): auto-captured & value-gated chat turns awaiting Sleep.
  2. Consolidated Expert Registry (`sleep_experts`): HOT / COLD_SSD / ARCHIVED experts + page stats + pinned flags + raw centroids.
  3. Sleep Job Audit Log (`sleep_runs`): history of nightly, idle, manual, and belief-revision sleep cycles.
  4. Shadow Router Checkpoint (`shadow_state.pt`): persistent VRAM Shadow Router Rows & calibrated layer means for instant warm restart.
  5. Pending-Queue BM25/Keyword Working-Memory Lookup: Day-0 recall for unconsolidated Wake items BEFORE Sleep runs (zero prompt bloat once consolidated!).
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+|[가-힣]+")

KO_SUFFIX_RE = re.compile(
    r"(에서는|으로는|이라고|이라는|에서|으로|부터|까지|에게|한테|하고|보다|처럼|은|는|이|가|을|를|에|의|로|와|과|도|만)$"
)

SEARCH_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "what", "when", "where", "which", "who", "how", "why", "does", "did", "can", "could",
        "would", "should", "will", "about", "into", "your", "their", "there", "then", "than", "also",
        "please", "tell", "explain", "show", "give", "make", "using", "used", "use",
        "그리고", "하지만", "그런데", "그래서", "무엇", "어떤", "어떻게", "알려줘", "설명해", "대해", "관련",
        "있는", "없는", "하는", "되는", "입니다", "있습니다", "해주세요", "해줘", "뭐야", "인가요",
    }
)

TRIVIAL_PATTERNS = [
    re.compile(r"^\s*(hi|hello|hey|yo|ok|okay|thanks|thank you|thx|bye|안녕|감사|고마워|네|응|ㅇㅇ|ㅎㅎ|ㅋㅋ)\W*$", re.IGNORECASE),
]

REMEMBER_CUE_RE = re.compile(
    r"(remember\s+this|remember\s+that|save\s+this|don't\s+forget|note\s+that|my\s+name\s+is|i\s+prefer|"
    r"기억해|외워|잊지\s*마|메모해|저장해|내\s*설정|앞으로\s*항상|바뀌었어|변경되었어|업데이트)",
    re.IGNORECASE,
)


def tokenize_terms(text: str) -> List[str]:
    terms: List[str] = []
    for raw in TOKEN_RE.findall(text or ""):
        t = raw.lower().strip("._-")
        if len(t) < 2:
            continue
        terms.append(t)
        if "가" <= t[0] <= "힣" and len(t) >= 3:
            stem = KO_SUFFIX_RE.sub("", t)
            if len(stem) >= 2 and stem != t:
                terms.append(stem)
    return terms


def split_long_text_into_chunks(
    text: str,
    max_chars: int = 2200,
    overlap_chars: int = 160,
) -> List[str]:
    """
    Split arbitrarily long text/documents into natural chunks for 4K-fixed Sleep consolidation.
    Preserves Markdown headings, paragraph boundaries, sentence boundaries, and boundary overlap
    so cross-boundary facts survive chunking without expanding the 4K KV cache.
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    max_chars = max(300, int(max_chars))
    overlap_chars = max(0, min(int(overlap_chars), max_chars // 3))
    if len(raw) <= max_chars:
        return [raw]

    # 1. Split into semantic blocks (Markdown headings or blank-line paragraphs)
    blocks: List[str] = []
    cur_lines: List[str] = []
    for line in raw.split("\n"):
        is_heading = bool(re.match(r"^\s*#{1,6}\s+\S", line))
        if is_heading and cur_lines:
            blk = "\n".join(cur_lines).strip()
            if blk:
                blocks.append(blk)
            cur_lines = [line]
        elif not line.strip():
            if cur_lines:
                blk = "\n".join(cur_lines).strip()
                if blk:
                    blocks.append(blk)
                cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        blk = "\n".join(cur_lines).strip()
        if blk:
            blocks.append(blk)

    # 2. Break oversized blocks by sentences/lines -> hard slices
    atoms: List[str] = []
    for blk in blocks:
        if len(blk) <= max_chars:
            atoms.append(blk)
            continue
        parts = re.split(r"(?<=[.!?。])\s+|\n+", blk)
        sub = ""
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if len(p) > max_chars:
                if sub:
                    atoms.append(sub)
                    sub = ""
                step = max(128, max_chars - overlap_chars)
                for i in range(0, len(p), step):
                    piece = p[i : i + max_chars].strip()
                    if piece:
                        atoms.append(piece)
            elif not sub:
                sub = p
            elif len(sub) + 1 + len(p) <= max_chars:
                sub = sub + "\n" + p
            else:
                atoms.append(sub)
                sub = p
        if sub:
            atoms.append(sub)

    # 3. Pack atoms into chunks <= max_chars with boundary overlap
    chunks: List[str] = []
    cur = ""
    for atom in atoms:
        if not cur:
            cur = atom
            continue
        if len(cur) + 2 + len(atom) <= max_chars:
            cur = cur + "\n\n" + atom
        else:
            chunks.append(cur)
            if overlap_chars > 0:
                tail = cur[-overlap_chars:]
                m = re.search(r"\s+", tail)
                if m and m.end() < len(tail) - 24:
                    tail = tail[m.end() :]
                tail = tail.strip()
                if tail and len(tail) + 2 + len(atom) <= max_chars:
                    cur = tail + "\n\n" + atom
                else:
                    cur = atom
            else:
                cur = atom
    if cur:
        chunks.append(cur)
    return chunks


def encode_f32_b64(arr: Optional[np.ndarray]) -> str:
    if arr is None:
        return ""
    vec = np.asarray(arr, dtype=np.float32).reshape(-1)
    return base64.b64encode(vec.tobytes()).decode("ascii")


def decode_f32_b64(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str.encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).copy()


def score_wake_candidate(user_text: str, assistant_text: str, prompt_nll: float) -> Tuple[float, bool, str]:
    """
    Lightweight real-time Value & Noise Gate before queuing into Wake Buffer.
    Returns (value_score in [0,1], should_capture, reason).
    """
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if len(u) < 6:
        return 0.0, False, "too_short"
    for pat in TRIVIAL_PATTERNS:
        if pat.match(u):
            return 0.05, False, "trivial_greeting"

    score = 0.0
    reasons = []

    if REMEMBER_CUE_RE.search(u):
        score += 0.55
        reasons.append("explicit_memory_cue")

    # Prompt Surprise (Query-NLL): novel entities/jargon elevate NLL above base prior (~1.2-2.2 baseline)
    nll_bonus = max(0.0, min(0.40, (prompt_nll - 1.35) / 3.0))
    if nll_bonus > 0.08:
        score += nll_bonus
        reasons.append(f"surprise_nll={prompt_nll:.2f}")

    # Declarative / factual density (numbers, identifiers, proper nouns, colons, structured specs)
    has_code_or_id = bool(re.search(r"([A-Z]{2,}-\d+|0x[0-9a-fA-F]+|\d{2,}|:[0-9]{2,5}|v\d+\.\d+)", u + " " + a))
    if has_code_or_id:
        score += 0.22
        reasons.append("specific_identifiers")

    if len(u) >= 40 and ("?" not in u or REMEMBER_CUE_RE.search(u)):
        score += 0.20
        reasons.append("declarative_input")

    # Avoid capturing bare generic code generation boilerplate without user-specific assertions
    if u.lower().startswith(("write a python", "explain what", "how does", "translate ")) and not REMEMBER_CUE_RE.search(u):
        score -= 0.25
        reasons.append("generic_query_penalty")

    score = max(0.0, min(1.0, score))
    capture = score >= 0.35
    reason_str = ",".join(reasons) if reasons else f"nll={prompt_nll:.2f}"
    return round(score, 3), capture, reason_str


class MemoryStore:
    """Thread-safe persistent SQLite + NVMe SSD registry for LocalSleep."""

    def __init__(self, state_dir: str):
        self.state_dir = os.path.abspath(state_dir)
        self.ssd_dir = os.path.join(self.state_dir, "ssd_experts")
        self.archive_dir = os.path.join(self.state_dir, "_archive")
        self.db_path = os.path.join(self.state_dir, "localsleep.db")
        self.shadow_ckpt_path = os.path.join(self.state_dir, "shadow_state.pt")

        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.ssd_dir, exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS wake_episodes (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    source TEXT NOT NULL,
                    domain_hint TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    fact_summary TEXT NOT NULL,
                    qa_json TEXT NOT NULL,
                    surprise_nll REAL NOT NULL DEFAULT 0.0,
                    value_score REAL NOT NULL DEFAULT 0.5,
                    capture_reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    target_eid TEXT DEFAULT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sleep_experts (
                    eid TEXT PRIMARY KEY,
                    domain_name TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    facts_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    ssd_path_q8 TEXT NOT NULL,
                    ssd_path_bf16 TEXT NOT NULL,
                    size_mb_q8 REAL NOT NULL DEFAULT 0.0,
                    size_mb_bf16 REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'COLD_SSD',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    activity_score REAL NOT NULL DEFAULT 1.0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    fault_count INTEGER NOT NULL DEFAULT 0,
                    eviction_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at REAL NOT NULL DEFAULT 0.0,
                    last_cold_ms REAL NOT NULL DEFAULT 0.0,
                    selectivity_ratio REAL NOT NULL DEFAULT 0.0,
                    centroid_b64 TEXT NOT NULL DEFAULT ''
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sleep_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    finished_at REAL DEFAULT NULL,
                    trigger_mode TEXT NOT NULL,
                    episodes_processed INTEGER NOT NULL DEFAULT 0,
                    experts_created INTEGER NOT NULL DEFAULT 0,
                    experts_revised INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'RUNNING',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    log_tail TEXT NOT NULL DEFAULT ''
                );
                """
            )
            self._conn.commit()

    # -------------------------------------------------------------------------
    # Wake Buffer Operations
    # -------------------------------------------------------------------------

    def add_wake_episode(
        self,
        domain_hint: str,
        user_text: str,
        assistant_text: str,
        fact_summary: str,
        qa_pairs: List[Tuple[str, str]],
        source: str = "chat",
        surprise_nll: float = 0.0,
        value_score: float = 0.8,
        capture_reason: str = "manual",
    ) -> str:
        eid = f"w_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO wake_episodes
                (id, created_at, source, domain_hint, user_text, assistant_text, fact_summary, qa_json,
                 surprise_nll, value_score, capture_reason, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    eid,
                    now,
                    source,
                    domain_hint[:120],
                    user_text,
                    assistant_text,
                    fact_summary,
                    json.dumps(qa_pairs, ensure_ascii=False),
                    float(surprise_nll),
                    float(value_score),
                    capture_reason,
                ),
            )
            self._conn.commit()
        return eid

    def list_wake_episodes(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM wake_episodes WHERE status=? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM wake_episodes ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["qa_pairs"] = json.loads(d.pop("qa_json", "[]"))
            except Exception:
                d["qa_pairs"] = []
            out.append(d)
        return out

    def update_wake_status(self, wid: str, status: str, target_eid: Optional[str] = None):
        with self._lock:
            self._conn.execute(
                "UPDATE wake_episodes SET status=?, target_eid=COALESCE(?, target_eid) WHERE id=?",
                (status, target_eid, wid),
            )
            self._conn.commit()

    def get_wake_episode(self, wid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM wake_episodes WHERE id=?", (wid,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["qa_pairs"] = json.loads(d.pop("qa_json", "[]"))
        except Exception:
            d["qa_pairs"] = []
        return d

    def has_wake_by_reason(self, capture_reason: str) -> Optional[str]:
        """Return existing wake episode id if capture_reason is already PENDING or CONSOLIDATED."""
        if not capture_reason:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM wake_episodes WHERE capture_reason=? AND status IN ('PENDING', 'CONSOLIDATED') LIMIT 1",
                (capture_reason,),
            ).fetchone()
        return str(row["id"]) if row is not None else None

    def count_pending_wake(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM wake_episodes WHERE status='PENDING'"
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def list_pinned_eids(self) -> set:
        with self._lock:
            rows = self._conn.execute("SELECT eid FROM sleep_experts WHERE status != 'ARCHIVED' AND pinned = 1").fetchall()
        return {r["eid"] for r in rows}

    def search_pending_working_memory(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Day-0 Instant Working Memory Bridge:
        Searches ONLY PENDING (unconsolidated) Wake entries via length-normalized BM25-like overlap
        so both concise notes and 2200-char chunked long documents/overflow turns are recallable
        immediately before Sleep runs (and prompt overhead returns to 0 once consolidated!).
        """
        raw_q = [t for t in tokenize_terms(query) if t not in SEARCH_STOPWORDS]
        q_terms = set(raw_q)
        if not q_terms:
            return []

        def _term_weight(tok: str) -> float:
            if any(c.isdigit() for c in tok) or "-" in tok or "_" in tok or len(tok) >= 6:
                return 1.6
            return 1.0

        q_weight = sum(_term_weight(t) for t in q_terms)
        pending = self.list_wake_episodes(status="PENDING", limit=500)
        scored = []
        for item in pending:
            doc_text = f"{item['domain_hint']} {item['fact_summary']} {item['user_text']}"
            d_set = {t for t in tokenize_terms(doc_text) if t not in SEARCH_STOPWORDS}
            if not d_set:
                continue
            overlap = q_terms & d_set
            if not overlap:
                continue
            hit_w = sum(_term_weight(t) for t in overlap)
            q_cov = hit_w / max(q_weight, 1e-6)
            len_norm = 1.0 / (1.0 + 0.18 * math.log1p(len(d_set) / 25.0))
            score = q_cov * len_norm
            if score >= 0.22:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:top_k]]

    # -------------------------------------------------------------------------
    # Sleep Expert Registry Operations
    # -------------------------------------------------------------------------

    def upsert_sleep_expert(
        self,
        eid: str,
        domain_name: str,
        summary: str,
        facts: List[Any],
        ssd_path_q8: str,
        ssd_path_bf16: str,
        size_mb_q8: float,
        size_mb_bf16: float,
        status: str,
        selectivity_ratio: float = 0.0,
        centroid: Optional[np.ndarray] = None,
        pinned: Optional[bool] = None,
    ):
        now = time.time()
        with self._lock:
            existing = self._conn.execute("SELECT eid, created_at, pinned, hit_count, fault_count FROM sleep_experts WHERE eid=?", (eid,)).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO sleep_experts
                    (eid, domain_name, summary, facts_json, created_at, updated_at, ssd_path_q8, ssd_path_bf16,
                     size_mb_q8, size_mb_bf16, status, pinned, activity_score, last_used_at, selectivity_ratio, centroid_b64)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, ?, ?, ?)
                    """,
                    (
                        eid,
                        domain_name,
                        summary,
                        json.dumps(facts, ensure_ascii=False),
                        now,
                        now,
                        ssd_path_q8,
                        ssd_path_bf16,
                        float(size_mb_q8),
                        float(size_mb_bf16),
                        status,
                        1 if pinned else 0,
                        now,
                        float(selectivity_ratio),
                        encode_f32_b64(centroid),
                    ),
                )
            else:
                pin_val = existing["pinned"] if pinned is None else (1 if pinned else 0)
                c_b64 = encode_f32_b64(centroid) if centroid is not None else self._conn.execute(
                    "SELECT centroid_b64 FROM sleep_experts WHERE eid=?", (eid,)
                ).fetchone()["centroid_b64"]
                self._conn.execute(
                    """
                    UPDATE sleep_experts
                    SET domain_name=?, summary=?, facts_json=?, updated_at=?,
                        ssd_path_q8=?, ssd_path_bf16=?, size_mb_q8=?, size_mb_bf16=?,
                        status=?, pinned=?, selectivity_ratio=?, centroid_b64=?
                    WHERE eid=?
                    """,
                    (
                        domain_name,
                        summary,
                        json.dumps(facts, ensure_ascii=False),
                        now,
                        ssd_path_q8,
                        ssd_path_bf16,
                        float(size_mb_q8),
                        float(size_mb_bf16),
                        status,
                        pin_val,
                        float(selectivity_ratio),
                        c_b64,
                        eid,
                    ),
                )
            self._conn.commit()

    def list_sleep_experts(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            if include_archived:
                rows = self._conn.execute("SELECT * FROM sleep_experts ORDER BY updated_at DESC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sleep_experts WHERE status != 'ARCHIVED' ORDER BY updated_at DESC"
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["facts"] = json.loads(d.pop("facts_json", "[]"))
            except Exception:
                d["facts"] = []
            d["pinned"] = bool(d.get("pinned", 0))
            d.pop("centroid_b64", None)
            out.append(d)
        return out

    def get_sleep_expert(self, eid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sleep_experts WHERE eid=?", (eid,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["facts"] = json.loads(d.pop("facts_json", "[]"))
        except Exception:
            d["facts"] = []
        d["pinned"] = bool(d.get("pinned", 0))
        d["centroid"] = decode_f32_b64(d.pop("centroid_b64", ""))
        return d

    def get_all_centroids(self) -> Dict[str, np.ndarray]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT eid, centroid_b64 FROM sleep_experts WHERE status != 'ARCHIVED' AND centroid_b64 != ''"
            ).fetchall()
        out = {}
        for r in rows:
            arr = decode_f32_b64(r["centroid_b64"])
            if arr is not None:
                out[r["eid"]] = arr
        return out

    def set_expert_pinned(self, eid: str, pinned: bool):
        with self._lock:
            self._conn.execute("UPDATE sleep_experts SET pinned=?, updated_at=? WHERE eid=?", (1 if pinned else 0, time.time(), eid))
            self._conn.commit()

    def sync_page_table_stats(self, page_table: Dict[str, Any]):
        """Sync live runtime hit/fault/eviction/status telemetry into SQLite."""
        with self._lock:
            for eid, entry in page_table.items():
                last_ms = entry.load_latencies_ms[-1] if entry.load_latencies_ms else 0.0
                self._conn.execute(
                    """
                    UPDATE sleep_experts
                    SET status=?, activity_score=?, hit_count=?, fault_count=?, eviction_count=?,
                        last_used_at=CASE WHEN ? = 'HOT' THEN ? ELSE last_used_at END,
                        last_cold_ms=CASE WHEN ? > 0 THEN ? ELSE last_cold_ms END
                    WHERE eid=?
                    """,
                    (
                        entry.status,
                        float(entry.activity_score),
                        int(entry.hit_count),
                        int(entry.page_fault_count),
                        int(entry.eviction_count),
                        entry.status,
                        time.time(),
                        float(last_ms),
                        float(last_ms),
                        eid,
                    ),
                )
            self._conn.commit()

    def archive_expert_files(self, eid: str) -> List[str]:
        """
        Zero-Deletion Policy: move expert .safetensors files into `_archive/` rather than unlinking,
        and mark the expert status='ARCHIVED' in SQLite.
        """
        moved = []
        stamp = int(time.time())
        with self._lock:
            row = self._conn.execute("SELECT ssd_path_q8, ssd_path_bf16 FROM sleep_experts WHERE eid=?", (eid,)).fetchone()
            if row:
                for path in (row["ssd_path_q8"], row["ssd_path_bf16"]):
                    if path and os.path.exists(path):
                        dst = os.path.join(self.archive_dir, f"{stamp}_{os.path.basename(path)}")
                        shutil.move(path, dst)
                        moved.append(dst)
                self._conn.execute(
                    "UPDATE sleep_experts SET status='ARCHIVED', updated_at=? WHERE eid=?",
                    (time.time(), eid),
                )
                self._conn.execute(
                    "UPDATE wake_episodes SET status='ARCHIVED' WHERE target_eid=?",
                    (eid,),
                )
                self._conn.commit()
        return moved

    # -------------------------------------------------------------------------
    # Sleep Run History
    # -------------------------------------------------------------------------

    def start_sleep_run(self, trigger_mode: str) -> str:
        run_id = f"sleep_{int(time.time())}_{uuid.uuid4().hex[:5]}"
        with self._lock:
            self._conn.execute(
                "INSERT INTO sleep_runs (run_id, started_at, trigger_mode, status) VALUES (?, ?, ?, 'RUNNING')",
                (run_id, time.time(), trigger_mode),
            )
            self._conn.commit()
        return run_id

    def finish_sleep_run(
        self,
        run_id: str,
        status: str,
        episodes_processed: int,
        experts_created: int,
        experts_revised: int,
        metrics: Dict[str, Any],
        log_tail: str = "",
    ):
        with self._lock:
            self._conn.execute(
                """
                UPDATE sleep_runs
                SET finished_at=?, status=?, episodes_processed=?, experts_created=?, experts_revised=?,
                    metrics_json=?, log_tail=?
                WHERE run_id=?
                """,
                (
                    time.time(),
                    status,
                    int(episodes_processed),
                    int(experts_created),
                    int(experts_revised),
                    json.dumps(metrics, ensure_ascii=False),
                    log_tail[-4000:],
                    run_id,
                ),
            )
            self._conn.commit()

    def list_sleep_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sleep_runs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["metrics"] = json.loads(d.pop("metrics_json", "{}"))
            except Exception:
                d["metrics"] = {}
            out.append(d)
        return out
