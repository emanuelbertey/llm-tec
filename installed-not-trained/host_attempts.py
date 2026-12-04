"""Keep the unedited host's full move lists for 5 and 6 disks (for the write-up's first figure)."""
import json

import torch
from transformers import StoppingCriteriaList

import baseline_hanoi as B
from host import load

tok, model = load()
out = {}
for n in (5, 6):
    shots = "".join(B.worked(k, "moves") for k in (1, 2, 3, 4))
    prompt = shots + B.worked(n, "moves").split("\n")[0] + "\n"
    ids = tok.encode(prompt, add_special_tokens=False)
    with torch.no_grad():
        gen = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=(2**n - 1) * 12 + 30, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id or 0, stopping_criteria=StoppingCriteriaList([B.StopOnErrorOrDone(tok, n, len(ids))]))
    text = tok.decode(gen[0, len(ids):])
    moves = [[int(d), s, t] for d, s, t in B.MOVE_RE.findall(text)]
    legal, solved = B.replay(n, text)
    out[n] = {"moves": moves, "legal": legal, "solved": solved}
    print(n, "disks:", len(moves), "moves written,", legal, "legal, solved", solved, flush=True)
json.dump(out, open("data/host_attempts.json", "w"))
