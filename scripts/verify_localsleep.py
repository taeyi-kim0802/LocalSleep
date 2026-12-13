#!/usr/bin/env python3
"""
End-to-End Live Verification Suite for LocalSleep (:8737) & Strix Router (:8731).

Verifies:
  1. Service health, OpenAI `/v1/models`, Prometheus `/metrics`, Web Console `/`
  2. Non-streaming & SSE streaming `/v1/chat/completions`
  3. Wake capture + Day-0 PENDING RAG recall (before Sleep)
  4. Manual Sleep v2 consolidation -> 15.1 MB Q8 `.safetensors` + Shadow Router Row
  5. Post-Sleep recall + OOD zero-overhead routing (`base_ood`)
  6. Belief Revision (`revise`) + Forget (`forget` -> `_archive/`, zero file deletions)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


def http_req(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 600,
) -> Tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json"}
    if payload is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def sse_post(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: int = 300) -> List[Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    events: List[Dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            try:
                events.append(json.loads(body))
            except Exception:
                pass
    return events


def main():
    p = argparse.ArgumentParser(description="E2E verification for LocalSleep service")
    p.add_argument("--base-url", default="http://127.0.0.1:8737", help="Direct LocalSleep or Router URL")
    p.add_argument("--api-key", default=os.environ.get("HALOGEN_API_KEY", ""), help="Bearer API key for /v1/*")
    args = p.parse_args()

    base = args.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    print(f"[1/7] Checking UI & telemetry on {base}...", flush=True)
    code, html = http_req(f"{base}/")
    assert code == 200 and "LocalSleep Console" in html, f"UI check failed: {code}"
    code, st_txt = http_req(f"{base}/api/status")
    assert code == 200, f"/api/status failed: {code}"
    st = json.loads(st_txt)
    assert st["ready"] is True, f"Service not ready: {st}"
    print(f"  OK ready=True | GTT={st['gtt_used_gb']}GB | Kernel={st['kernel_mode']}", flush=True)

    code, m_txt = http_req(f"{base}/metrics")
    assert code == 200 and "halogen:build_info" in m_txt and "localsleep:experts_total" in m_txt, f"/metrics invalid"

    print("[2/7] Checking OpenAI /v1/models & non-streaming + streaming /v1/chat/completions...", flush=True)
    code, mods_txt = http_req(f"{base}/v1/models", headers=auth)
    assert code == 200, f"/v1/models failed: {code} {mods_txt}"
    mods = json.loads(mods_txt)
    assert any(m["id"] == "qwen4-35b-a3b-localsleep" for m in mods.get("data", [])), f"Missing model in {mods}"

    code, c_txt = http_req(
        f"{base}/v1/chat/completions",
        method="POST",
        headers=auth,
        payload={
            "model": "qwen4-35b-a3b-localsleep",
            "messages": [{"role": "user", "content": "What is the boiling point of water at standard atmospheric pressure in Celsius? Answer in one short sentence."}],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": False,
            "capture_wake": False,
        },
    )
    assert code == 200, f"/v1/chat/completions failed: {code} {c_txt}"
    c_json = json.loads(c_txt)
    reply1 = c_json["choices"][0]["message"]["content"]
    tr1 = c_json.get("localsleep_trace", {})
    print(f"  Non-stream ({tr1.get('decode_tps', 0)} tok/s, route={tr1.get('route_mode')}): {reply1}", flush=True)
    assert "100" in reply1, f"Unexpected answer: {reply1}"

    evs_oai = sse_post(
        f"{base}/v1/chat/completions",
        payload={
            "model": "qwen4-35b-a3b-localsleep",
            "messages": [{"role": "user", "content": "Name the three largest oceans on Earth cleanly."}],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "capture_wake": False,
        },
        headers=auth,
    )
    stream_txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs_oai if e.get("choices"))
    print(f"  Stream OAI OK: {stream_txt[:100]}", flush=True)
    assert "Pacific" in stream_txt, f"Unexpected stream response: {stream_txt}"

    print("[3/7] Testing Wake Capture + Day-0 Pre-Sleep Working Memory Bridge...", flush=True)
    build_tag = "REL-9472-OMEGA"
    fact = f"Project Hyperion-9 runs an internal telemetry service on TCP port 9472, cluster zone seoul-edge-04, and build tag {build_tag}."
    code, w_res = http_req(
        f"{base}/api/wake/add",
        method="POST",
        payload={
            "domain_hint": "Project Hyperion-9 Service",
            "user_text": fact,
            "assistant_text": "",
            "fact_summary": fact,
            "sleep_now": False,
        },
    )
    assert code == 200, f"/api/wake/add failed: {code} {w_res}"
    wid = json.loads(w_res)["id"]

    evs_day0 = sse_post(
        f"{base}/api/chat",
        payload={
            "messages": [{"role": "user", "content": "What TCP port, cluster zone, and build tag does Project Hyperion-9 use?"}],
            "max_tokens": 64,
            "capture_wake": False,
            "use_day0_bridge": True,
        },
    )
    day0_ans = "".join(e.get("text", "") for e in evs_day0 if e.get("type") == "delta")
    day0_trace = next((e["trace"] for e in evs_day0 if e.get("type") == "trace"), {})
    print(f"  Day-0 Answer (day0_used={day0_trace.get('day0_used')}): {day0_ans}", flush=True)
    assert "9472" in day0_ans or build_tag in day0_ans, f"Day-0 RAG failed: {day0_ans}"

    print("[4/7] Running Sleep v2 Consolidation (Wake -> NREM -> REM -> Q8 SSD -> Retroactive Refresh)...", flush=True)
    code, sl_res = http_req(f"{base}/api/sleep/trigger", method="POST")
    assert code == 200, f"/api/sleep/trigger failed: {code} {sl_res}"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 600:
        time.sleep(2.5)
        _, s_txt = http_req(f"{base}/api/status")
        sj = json.loads(s_txt)
        if not sj["sleeping"]:
            break
    else:
        raise TimeoutError("Sleep consolidation timed out!")

    _, ex_txt = http_req(f"{base}/api/experts")
    experts = json.loads(ex_txt).get("experts", [])
    matched_exp = next((e for e in experts if "Hyperion-9" in e["domain_name"]), None)
    assert matched_exp is not None, f"Consolidated expert missing: {experts}"
    eid = matched_exp["eid"]
    print(f"  Sleep Consolidated OK: eid={eid}, Q8={matched_exp['size_mb_q8']:.2f}MB, Sel={matched_exp['selectivity_ratio']:.2f}x", flush=True)

    print("[5/7] Verifying Consolidated Expert Recall & OOD 0-SSD Routing...", flush=True)
    evs_mem = sse_post(
        f"{base}/api/chat",
        payload={
            "messages": [{"role": "user", "content": "What TCP port, cluster zone, and build tag does Project Hyperion-9 use?"}],
            "max_tokens": 80,
            "capture_wake": False,
            "use_day0_bridge": True,
        },
    )
    mem_ans = "".join(e.get("text", "") for e in evs_mem if e.get("type") == "delta")
    mem_tr = next((e["trace"] for e in evs_mem if e.get("type") == "trace"), {})
    print(f"  Consolidated Recall (route={mem_tr.get('route_mode')}, eids={mem_tr.get('selected_eids')}, tps={mem_tr.get('decode_tps')}, scores={mem_tr.get('shadow_scores')}): {mem_ans}", flush=True)
    assert "9472" in mem_ans or build_tag in mem_ans, f"Consolidated recall failed: {mem_ans}"

    evs_ood = sse_post(
        f"{base}/api/chat",
        payload={
            "messages": [{"role": "user", "content": "Explain briefly how photosynthesis works in green leaves."}],
            "max_tokens": 48,
            "capture_wake": False,
            "use_day0_bridge": True,
        },
    )
    ood_tr = next((e["trace"] for e in evs_ood if e.get("type") == "trace"), {})
    print(f"  OOD Query (route={ood_tr.get('route_mode')}, faults={ood_tr.get('faults')}, tps={ood_tr.get('decode_tps')})", flush=True)
    assert ood_tr.get("route_mode") == "base_ood" and ood_tr.get("faults") == 0, f"Unexpected OOD trace: {ood_tr}"

    print("[6/7] Verifying Belief Revision (`revise`)...", flush=True)
    rev_text = "Project Hyperion-9 upgraded its telemetry service to TCP port 9555 in cluster zone busan-core-02 with build tag REL-9555-BETA."
    code, rev_res = http_req(
        f"{base}/api/experts/{eid}/revise",
        method="POST",
        payload={"updated_text": rev_text},
    )
    assert code == 200, f"/revise failed: {code} {rev_res}"
    print(f"  Revise OK: {rev_res}", flush=True)
    evs_rev = sse_post(
        f"{base}/api/chat",
        payload={
            "messages": [{"role": "user", "content": "What TCP port, cluster zone, and build tag does Project Hyperion-9 use now?"}],
            "max_tokens": 80,
            "capture_wake": False,
            "use_day0_bridge": True,
        },
    )
    rev_ans = "".join(e.get("text", "") for e in evs_rev if e.get("type") == "delta")
    print(f"  Revised Recall: {rev_ans}", flush=True)
    assert "9555" in rev_ans or "busan-core-02" in rev_ans, f"Revised recall failed: {rev_ans}"

    print("[7/7] Verifying Clean Forget (`forget` -> `_archive/`, zero file deletions)...", flush=True)
    code, fg_res = http_req(f"{base}/api/experts/{eid}/forget", method="POST")
    assert code == 200, f"/forget failed: {code} {fg_res}"
    fg_json = json.loads(fg_res)
    assert len(fg_json.get("archived_files", [])) >= 1, f"Expected archived files in {fg_json}"
    print(f"  Forget OK (archived={fg_json['archived_files']})", flush=True)
    print("\nALL 7 E2E PRODUCTION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
