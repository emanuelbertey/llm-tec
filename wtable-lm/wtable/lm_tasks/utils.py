"""Doc processors for the Phase 3 dev-only lm-eval tasks (never used in the final suite)."""
import re


def sqa_nat(dataset):
    """ScienceQA, text-only items (no image) from natural + social science (language-science grammar items dropped)."""
    ds = dataset.filter(lambda x: x["image"] is None and x["subject"] in ("natural science", "social science"))

    def f(x):
        hint = (x["hint"] or "").strip()
        q = x["question"].strip()
        return {"query": (f"{hint}\n" if hint else "") + f"Question: {q}\nAnswer:"}

    return ds.map(f, remove_columns=["image"])


def cbt(dataset):
    """Children's Book Test: 20 context sentences, then the 21st sentence with each candidate filled into XXXXX."""
    def f(x):
        return {"ctx": " ".join(s.strip() for s in x["sentences"]),
                "filled": [x["question"].replace("XXXXX", o) for o in x["options"]],
                "gold": x["options"].index(x["answer"])}

    return dataset.map(f)


def codah(dataset):
    return dataset.filter(lambda x: x["correct_answer_idx"] >= 0 and x["question_category"] >= 0)


def art(dataset):
    """alpha-NLI: score hypothesis + second observation given the first observation."""
    def f(x):
        return {"opts": [x["hypothesis_1"] + " " + x["observation_2"], x["hypothesis_2"] + " " + x["observation_2"]],
                "gold": int(x["label"]) - 1}

    return dataset.map(f)


def dpr(dataset):
    """Definite Pronoun Resolution in WinoGrande partial-scoring form: the pronoun (first whole-word match) is replaced by
    each candidate; the shared continuation after it is what gets scored."""
    def f(x):
        m = re.search(r"\b" + re.escape(x["pronoun"]) + r"\b", x["sentence"])
        if m is None:
            return {"ctxs": ["", ""], "tail": "", "gold": -1}
        pre, post = x["sentence"][: m.start()], x["sentence"][m.end():]
        ctxs = []
        for c in x["candidates"]:
            c2 = c if pre == "" else (c[0].lower() + c[1:] if c[:4] in ("The ", "A ", "An ") or c[:2] == "A " else c)
            ctxs.append((pre + c2).strip() if pre else c)
        return {"ctxs": ctxs, "tail": post.strip(), "gold": int(x["label"])}

    return dataset.map(f).filter(lambda x: x["gold"] >= 0 and x["tail"] != "")


def dpr_text(doc):
    return doc["gold"]


def dpr_choices(doc):
    return doc["ctxs"]


def dpr_target(doc):
    return doc["tail"]
