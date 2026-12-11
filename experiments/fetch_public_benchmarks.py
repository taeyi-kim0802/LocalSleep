"""
Fast, rate-limit-free loader for the 4 official public benchmarks (Phase 2 Step 1):
  1. SQuAD v1.1 dev-v1.1.json (official Stanford SQuAD release)
  2. CLINC150 data_full.json (official Larson et al., EMNLP 2019 repo)
  3. GSM8K test.jsonl (official OpenAI grade-school-math repo)
  4. MMLU test subset (official cais/mmlu via 5 spaced API calls)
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
import time
import urllib.parse
import urllib.request
from collections import defaultdict

OUT_PATH = os.path.join(_WORK_DIR, "public_data_raw.json")


def fetch_url(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sleep-moe-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_squad_candidates():
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    raw = json.loads(fetch_url(url).decode("utf-8"))
    candidates = []
    # Pick 1 rich passage (5-6 QAs, 400-1200 chars) per distinct article across 25 articles
    for art in raw["data"]:
        title = art["title"].replace("_", " ").strip()
        best = None
        for para in art["paragraphs"]:
            ctx = para["context"].strip()
            qas = para["qas"]
            if 400 <= len(ctx) <= 1250 and len(qas) >= 5:
                cleaned_qas = []
                for qa in qas[:6]:
                    ans = list(dict.fromkeys([a["text"].strip() for a in qa["answers"] if a["text"].strip()]))
                    if ans:
                        cleaned_qas.append({"id": qa["id"], "question": qa["question"].strip(), "answers": ans})
                if len(cleaned_qas) >= 5:
                    best = {"title": title, "context": ctx, "qas": cleaned_qas}
                    break
        if best:
            candidates.append(best)
    # Deterministic spread of 20 distinct articles so Zero-Prior filtering finds genuinely unknown passages!
    step = max(1, len(candidates) // 20)
    picked = candidates[::step][:20]
    print(f"Fetched {len(picked)} official SQuAD v1.1 dev article passages (out of {len(candidates)} eligible)", flush=True)
    return picked


def fetch_clinc150():
    url = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
    raw = json.loads(fetch_url(url).decode("utf-8"))

    DOMAIN_INTENTS = {
        "clinc_banking": ["transfer", "balance", "freeze_account", "routing"],
        "clinc_travel": ["book_flight", "carry_on", "lost_luggage", "vaccines"],
        "clinc_work": ["pto_request", "w2", "direct_deposit", "payday"],
        "clinc_auto": ["tire_pressure", "oil_change_when", "gas", "jump_start"],
        "clinc_dining": ["recipe", "calories", "restaurant_reservation", "meal_suggestion"],
    }

    tr_map = defaultdict(list)
    te_map = defaultdict(list)
    for text, label in raw["train"]:
        tr_map[label].append(text.strip())
    for text, label in raw["test"]:
        te_map[label].append(text.strip())

    domains = []
    for dom_id, intents in DOMAIN_INTENTS.items():
        tr_items, te_items = [], []
        for nm in intents:
            assert len(tr_map[nm]) >= 6 and len(te_map[nm]) >= 4, f"Missing intent {nm}"
            for txt in tr_map[nm][:6]:
                tr_items.append({"text": txt, "intent": nm})
            for txt in te_map[nm][:4]:
                te_items.append({"text": txt, "intent": nm})
        domains.append({"eid": dom_id, "intents": intents, "train": tr_items, "test": te_items})
        print(f"  {dom_id}: intents={intents} | train={len(tr_items)}, test={len(te_items)}", flush=True)
    return domains


def fetch_gsm8k(n_total: int = 20):
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    lines = fetch_url(url).decode("utf-8").splitlines()
    items = []
    for ln in lines[:n_total]:
        row = json.loads(ln)
        ans_raw = row["answer"]
        m = re.search(r"####\s*([^\s]+)", ans_raw)
        num = m.group(1).replace(",", "").strip() if m else ""
        items.append({"question": row["question"].strip(), "answer_num": num, "solution": ans_raw.strip()})
    print(f"Fetched {len(items)} official GSM8K test problems", flush=True)
    return items


def fetch_mmlu(n_total: int = 30):
    """Fetch 30 diverse MMLU test items using ONLY 6 spaced API calls (length=50, pick 5 per call)."""
    letters = ["A", "B", "C", "D"]
    items = []
    offsets = [0, 2300, 4600, 6900, 9200, 11500]
    for off in offsets:
        url = f"https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config=all&split=test&offset={off}&length=50"
        d = json.loads(fetch_url(url).decode("utf-8"))
        # Pick 5 spread rows from this 50-row slice
        for idx in (0, 10, 20, 30, 40):
            row = d["rows"][idx]["row"]
            items.append(
                {
                    "subject": row["subject"],
                    "question": row["question"].strip(),
                    "choices": [c.strip() for c in row["choices"]],
                    "answer_letter": letters[int(row["answer"])],
                }
            )
        time.sleep(0.5)
    subjects = sorted(set(x["subject"] for x in items))
    print(f"Fetched {len(items)} official MMLU test Qs across {len(subjects)} subjects: {subjects}", flush=True)
    return items[:n_total]


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print("=== Fetching Official Public Benchmarks (Direct Sources) ===", flush=True)
    squad = fetch_squad_candidates()
    clinc = fetch_clinc150()
    gsm8k = fetch_gsm8k(20)
    mmlu = fetch_mmlu(30)

    payload = {
        "squad_candidates": squad,
        "clinc_domains": clinc,
        "mmlu": mmlu,
        "gsm8k": gsm8k,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved official public benchmarks -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
