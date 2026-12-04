"""Load the host model and expose the pieces the graft needs."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-4B-Base"
OPEN, CLOSE = "<|quad_start|>", "<|quad_end|>"  # call syntax: OPEN digits CLOSE -> next token
DIGIT_IDS = list(range(15, 25))  # tokens '0'..'9'


def load(device=None, dtype=torch.float32):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.eval().requires_grad_(False)
    model.to(device)
    return tok, model


def layers(model):
    return model.model.layers


@torch.no_grad()
def next_token_logits(tok, model, prompts, batch=32):
    """Logits for the token after each prompt. Prompts are run one length-bucket at a time (no padding)."""
    out = [None] * len(prompts)
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    by_len = {}
    for i, e in enumerate(enc):
        by_len.setdefault(len(e), []).append(i)
    for _, idxs in by_len.items():
        for j in range(0, len(idxs), batch):
            chunk = idxs[j : j + batch]
            ids = torch.tensor([enc[i] for i in chunk], device=model.device)
            logits = model(input_ids=ids).logits[:, -1].float().cpu()
            for i, l in zip(chunk, logits):
                out[i] = l
    return torch.stack(out)
