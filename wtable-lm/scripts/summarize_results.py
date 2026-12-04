"""Print the paper tables from results/ (no GPU needed).

  python scripts/summarize_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
MAIN = ["sciq", "arc_easy", "piqa", "hellaswag", "winogrande", "openbookqa", "blimp", "art", "csqa_cloze", "cbt_ne"]
OTHER = ["lambada_openai", "arc_challenge", "xstorycloze_en", "cbt_cn", "scienceqa_nat", "social_iqa", "codah", "qasc",
         "qa_wikidata", "dpr", "mmlu_continuation"]


def flat(d: dict) -> dict:
    """{task: metrics} from the per-GPU / per-task eval JSONs (lm-eval nests {task: {task: metrics}})."""
    out = {}
    for k, v in d.items():
        if not isinstance(v, dict) or k.startswith("_"):
            continue
        if k in ("gpu0", "gpu1") or k.startswith("summary_"):
            out.update(flat(v))
        elif k in v and isinstance(v[k], dict):
            out[k] = v[k]
        elif any(isinstance(x, dict) for x in v.values()):
            continue
        else:
            out[k] = v
    return out


def score(m: dict | None) -> float | None:
    if not m:
        return None
    for key in ("acc_norm,none", "acc,none"):
        if key in m:
            return 100 * m[key]
    return None


def bpb(d: dict) -> float | None:
    for g in (d, d.get("gpu0", {}), d.get("summary_g0", {})):
        if "_test_bpb_1024" in g:
            return g["_test_bpb_1024"]["bpb"]
    return None


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def benchmarks():
    T = json.load(open(R / "benchmarks/table_model_T.json"))
    B = json.load(open(R / "benchmarks/baseline_B.json"))
    Q = json.load(open(R / "benchmarks/qwen35_0.8b.json"))
    t, b, q = flat(T), flat(B), Q["lm_eval"]
    print(f"test BPB (FineWeb-Edu, 2,000 docs, len 1024): T {bpb(T):.4f} | B {bpb(B):.4f} | "
          f"Qwen3.5-0.8B {Q['bpb']['results']['test@1024']['bpb']:.4f}\n")
    for name, tasks in (("main table (acc_norm where available, else acc)", MAIN), ("other tasks", OTHER)):
        print(f"{name}\n| task | T | B | T - B | Qwen3.5-0.8B |\n|---|---|---|---|---|")
        st, sb = [], []
        for k in tasks:
            a, c = score(t.get(k)), score(b.get(k))
            st.append(a); sb.append(c)
            print(f"| {k} | {fmt(a)} | {fmt(c)} | {fmt(None if a is None or c is None else a - c, 2)} | {fmt(score(q.get(k)))} |")
        ok = [(x, y) for x, y in zip(st, sb) if x is not None and y is not None]
        mt, mb = sum(x for x, _ in ok) / len(ok), sum(y for _, y in ok) / len(ok)
        print(f"| **mean** | {mt:.2f} | {mb:.2f} | {mt - mb:+.2f} | |\n")
    allk = [k for k in MAIN + OTHER if score(t.get(k)) is not None and score(b.get(k)) is not None]
    mt, mb = (sum(score(m[k]) for k in allk) / len(allk) for m in (t, b))
    print(f"all {len(allk)} tasks: T {mt:.2f} | B {mb:.2f} | T - B {mt - mb:+.2f}\n")


def editing():
    rows = [("T + edit layer (proposed)", "T_overlay_run.json"), ("T full fine-tuning", "T_ft_run.json"),
            ("T table rules (old WSP)", "T_wsp_rules_run.json"), ("B full fine-tuning", "B_ft_run.json"),
            ("B LoRA", "B_lora_run.json"), ("B LoRA merge", "B_lora_merge_run.json")]
    print("WikiBigEdit T1 sequential editing (EM %, loc keep %, val BPB change)\n"
          "| method | N | update | rephrase | persona | loc keep | dBPB | dev-9 |\n|---|---|---|---|---|---|---|---|")
    for name, f in rows:
        d = json.load(open(R / "editing" / f))
        pre = d["pre"]["val_bpb_2000"]
        for p in d["points"]:
            dev9 = p.get("dev9", {}).get("mean")
            print(f"| {name} | {p['N']} | {p['update']['em']:.1f} | {p['rephrase']['em']:.1f} | {p['persona']['em']:.1f} | "
                  f"{p['loc_keep']:.1f} | {p['val_bpb_2000'] - pre:+.4f} | {fmt(dev9, 2)} |")
        print(f"| ({name}: hp {d['hp']}) | | | | | | | |")


if __name__ == "__main__":
    benchmarks()
    editing()
