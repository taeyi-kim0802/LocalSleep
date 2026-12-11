"""
Fetch expanded 200-item Official Public OOD Benchmark (Workshop Reinforcement Suite):
  - 150 Official `cais/mmlu` test items across 15 evenly spaced strata of the 14,042-item test set
  -  50 Official `openai/gsm8k` test problems
Saved to ./public_ood_200.json (never modifies public_data_raw.json).
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO_ROOT, 'src'), os.path.join(_REPO_ROOT, 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_WORK_DIR = os.environ.get('SLEEP_MOE_WORKDIR', _REPO_ROOT)

import json
import re
import time
import urllib.error
import urllib.request

OUT_PATH = os.path.join(_WORK_DIR, "public_ood_200.json")


def fetch_url(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sleep-moe-research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                wait = 3.0 * (attempt + 1)
                print(f"  HTTP 429, sleeping {wait:.1f}s...", flush=True)
                time.sleep(wait)
                continue
            raise


def fetch_gsm8k(n_total: int = 50):
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    lines = fetch_url(url).decode("utf-8").splitlines()
    items = []
    for ln in lines[:n_total]:
        row = json.loads(ln)
        ans_raw = row["answer"]
        m = re.search(r"####\s*([^\s]+)", ans_raw)
        num = m.group(1).replace(",", "").strip() if m else ""
        items.append({"question": row["question"].strip(), "answer_num": num})
    print(f"Fetched {len(items)} official GSM8K test problems", flush=True)
    return items


def fetch_mmlu_150():
    letters = ["A", "B", "C", "D"]
    items = []
    offsets = [i * 900 for i in range(15)]  # 0 .. 12600 across 14,042 rows
    for off in offsets:
        url = f"https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config=all&split=test&offset={off}&length=50"
        d = json.loads(fetch_url(url).decode("utf-8"))
        rows = d["rows"]
        for idx in range(0, min(50, len(rows)), 5):  # 10 spread rows per stratum
            row = rows[idx]["row"]
            items.append(
                {
                    "subject": row["subject"],
                    "question": row["question"].strip(),
                    "choices": [c.strip() for c in row["choices"]],
                    "answer_letter": letters[int(row["answer"])],
                }
            )
        time.sleep(0.8)
    subjects = sorted(set(x["subject"] for x in items))
    print(f"Fetched {len(items)} official MMLU test Qs across {len(subjects)} subjects: {subjects}", flush=True)
    return items


def main():
    gsm8k = fetch_gsm8k(50)
    mmlu = fetch_mmlu_150()
    assert len(mmlu) == 150 and len(gsm8k) == 50, f"Unexpected counts: {len(mmlu)}, {len(gsm8k)}"
    payload = {"mmlu_150": mmlu, "gsm8k_50": gsm8k}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved 200-item Official OOD dataset -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
