"""Build the WikiBigEdit T1 editing data used by wtable/edit_wbe.py.

Source: lukasthede/WikiBigEdit, file wiki_big_edit_20240201_20240220.json (T1, Apache-2.0).
Filter: tag new/update, every text field a non-empty string without a newline, no '->' in the answer / question /
subject / relation. 26,234 facts pass.

  dev    500 facts    hyperparameter selection only (edit_wbe.py mode "dev")
  stream 10,000 facts the sequential edit stream that is reported (mode "run", N = 10 .. 10,000)
  pool   the remaining 15,734 facts, used only as unscored distractor edits mixed into dev

  python scripts/prepare_wikibigedit.py --out data/wbe_t1_prep.json [--raw wiki_big_edit_20240201_20240220.json]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

FIELDS = ("subject", "relation", "object", "update", "rephrase", "personas", "ans", "loc", "loc_ans")
SOURCE = "lukasthede/WikiBigEdit wiki_big_edit_20240201_20240220.json (T1, Apache-2.0)"


def load_raw(path: str):
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("lukasthede/WikiBigEdit", "wiki_big_edit_20240201_20240220.json", repo_type="dataset")
    return json.load(open(path, encoding="utf-8"))


def valid_facts(raw):
    ok = []
    for i, e in enumerate(raw):
        if e.get("tag") not in ("new", "update"):
            continue
        f = {k: e.get(k) for k in FIELDS}
        if not all(isinstance(v, str) and v.strip() for v in f.values()):
            continue
        if "\n" in "".join(f.values()) or "->" in f["ans"] + f["update"] + f["subject"] + f["relation"]:
            continue
        f["id"] = i
        f["tag"] = e["tag"]
        ok.append(f)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="", help="local copy of the T1 json (downloaded from the Hub if empty)")
    ap.add_argument("--out", default="data/wbe_t1_prep.json")
    a = ap.parse_args()
    ok = valid_facts(load_raw(a.raw))
    by_id = sorted(ok, key=lambda f: f["id"])
    random.Random(0).shuffle(ok)
    dev, stream = ok[:500], ok[500:10500]
    used = {f["id"] for f in dev + stream}
    pool = [f for f in by_id if f["id"] not in used]
    random.Random(1).shuffle(pool)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"source": SOURCE, "filter": "tag new/update, all text fields non-empty strings, no newline/'->'",
               "shuffle_seed": 0, "n_valid": len(ok), "dev": dev, "stream": stream, "pool": pool,
               "pool_note": "valid T1 facts not in dev/stream, shuffled seed 1; dev-time distractor edits only (never scored)"},
              open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"valid {len(ok)} | dev {len(dev)} | stream {len(stream)} {dict(Counter(f['tag'] for f in stream))} | "
          f"pool {len(pool)} -> {out}")


if __name__ == "__main__":
    main()
