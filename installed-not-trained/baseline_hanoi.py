"""What the unedited host does on Tower of Hanoi by itself, from worked examples.

Two styles, both written by the host token by token:
  moves   one line per move
  state   one line per move followed by the contents of every peg (a scratchpad, its best effort)
Each answer is replayed move by move. Generation stops at the first illegal move or at "Done.".
"""
import json
import re
import time

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from host import load

PEGS = "ABC"
MOVE_RE = re.compile(r"Move disk (\d+) from ([ABC]) to ([ABC])")


def solve(n, src=0, dst=2, aux=1):
    if n == 0:
        return []
    return solve(n - 1, src, aux, dst) + [(n, src, dst)] + solve(n - 1, aux, dst, src)


def show(pegs):
    return " | ".join(f"{PEGS[i]}: {' '.join(map(str, pegs[i])) or '-'}" for i in range(3))


def worked(n, style):
    pegs = [list(range(n, 0, -1)), [], []]
    lines = [f"Tower of Hanoi with {n} disks. Pegs A, B, C. All disks start on A, largest at the bottom. Move them all to C. Disk 1 is the smallest."]
    if style == "state":
        lines.append(f"Start: {show(pegs)}")
    for d, s, t in solve(n):
        pegs[t].append(pegs[s].pop())
        lines.append(f"Move disk {d} from {PEGS[s]} to {PEGS[t]}" + (f" -> {show(pegs)}" if style == "state" else ""))
    return "\n".join(lines) + "\nDone.\n\n"


def replay(n, text):
    """(number of legal moves before the first problem, solved?)"""
    pegs = [list(range(n, 0, -1)), [], []]
    legal = 0
    for line in text.split("\n"):
        if line.startswith("Done"):
            break
        m = MOVE_RE.match(line)
        if not m:
            continue
        d, s, t = int(m.group(1)), PEGS.index(m.group(2)), PEGS.index(m.group(3))
        if not pegs[s] or pegs[s][-1] != d or (pegs[t] and pegs[t][-1] < d) or s == t:
            return legal, False
        pegs[t].append(pegs[s].pop())
        legal += 1
    return legal, len(pegs[2]) == n


def reached_goal(n, text):
    """Did the legal part of the answer ever have every disk on C? (An answer can solve the puzzle and then keep going.)"""
    pegs = [list(range(n, 0, -1)), [], []]
    for line in text.split("\n"):
        m = MOVE_RE.match(line)
        if not m:
            continue
        d, s_, t = int(m.group(1)), PEGS.index(m.group(2)), PEGS.index(m.group(3))
        if not pegs[s_] or pegs[s_][-1] != d or (pegs[t] and pegs[t][-1] < d) or s_ == t:
            return False
        pegs[t].append(pegs[s_].pop())
        if len(pegs[2]) == n:
            return True
    return False


class StopOnErrorOrDone(StoppingCriteria):
    def __init__(self, tok, n, start):
        self.tok, self.n, self.start = tok, n, start

    def __call__(self, input_ids, scores, **kw):
        text = self.tok.decode(input_ids[0, self.start :])
        if "Done." in text:
            return True
        done_lines = text.rsplit("\n", 1)[0] if "\n" in text else ""
        legal, _ = replay(self.n, done_lines)
        return legal < len(MOVE_RE.findall(done_lines))  # a completed line was illegal


if __name__ == "__main__":
    tok, model = load()
    out = []
    for style, per_move in (("moves", 12), ("state", 40)):
        shots = "".join(worked(k, style) for k in (1, 2, 3, 4))
        for n in (3, 5, 6, 7, 8):
            prompt = shots + worked(n, style).split("\n")[0] + "\n" + (f"Start: {show([list(range(n, 0, -1)), [], []])}\n" if style == "state" else "")
            ids = tok.encode(prompt, add_special_tokens=False)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=(2**n - 1) * per_move + 30, do_sample=False,
                                     use_cache=True, pad_token_id=tok.pad_token_id or 0,
                                     stopping_criteria=StoppingCriteriaList([StopOnErrorOrDone(tok, n, len(ids))]))
            text = tok.decode(gen[0, len(ids) :])
            legal, solved = replay(n, text)
            print(f"{style:<6} {n} disks ({2**n - 1:3d} moves needed): {legal:3d} legal moves, then {'solved' if solved else 'failed'}  ({time.time() - t0:.0f}s)", flush=True)
            out.append({"style": style, "n": n, "legal": legal, "solved": solved, "tail": text[-300:]})
    json.dump(out, open("data/baseline_hanoi.json", "w"), indent=1)
