# Installed, not trained

Code, patches and results for *Installed, not trained: plugging programs into a model's weights*.

A program is written into the existing weights of `Qwen/Qwen3.5-4B-Base` with no training: every changed number is a closed-form function of the model's weights and a small table describing the program. One attention head of the first layer becomes a tape machine that the model's own token loop drives. A program ships as a 10.6 MB patch that installs, stacks with other patches and uninstalls bit for bit.

- Paper: `paper/main.tex` (figures in `paper/figures`, drawn by `paper/make_figures.py`)
- Interactive article: `writeup/` (sources) and `writeup/snapshot/installed-not-trained.html` (one self-contained page)

## Run a program

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and about 20 GB of memory: the model must be loaded at 32-bit precision (the edits do not survive half precision). The first run downloads the model from Hugging Face.

```bash
uv sync
uv run python wi.py hanoi 5
uv run python wi.py rule110 0001101111 --lines 20
uv run python wi.py add 1011 0110
```

Each command loads the unmodified model, applies a patch from `patches/`, types the first line of tape, lets the model write the rest, and compares the result with plain-Python reference code.

## Layout

| Path | What it is |
| --- | --- |
| `tape.py` | The tape machine: builds one head's weights from a program's table |
| `programs/` | Tower of Hanoi, Rule 110, binary adder and checksum, each with its reference |
| `patch.py`, `registry.py`, `patches/` | The patch format, the three programs as patches, and the launchable build as a file |
| `tape2.py`, `graft2.py` | The launchable build: quiet write at the first layer, announcer at the last |
| `graft.py`, `selfcall.py`, `selfstart.py` | The checksum edit and the experiments in which the model calls a program itself |
| `test_*.py`, `verify.py` | Exactness tests against the references |
| `night_*.py`, `data/night/` | The measurements behind the paper's figures and tables, and their results |
| `baseline_hanoi.py`, `night_lora.py` | The prompting and fine-tuning baselines (the only code that uses gradients) |
| `explore*.py` | Read-only measurements used to choose the head, the port directions and the announcer's neurons |
| `graft_v1_lstsq.py` | An early least-squares version, kept as a record; it breaks the no-fitting rule and is not used |

`data/wiki/` (Wikipedia introductions in twelve languages, used for one cost measurement) is not included; `fetch_wiki.py` downloads it. `data/tape_priv.pt` is a cache that `tape.py` rebuilds.

## Notes

- The patches contain rows of modified weights derived from Qwen3.5-4B-Base, which is released under Apache-2.0.
- The `.pt` files in `data/` are PyTorch pickles; load them only from a copy you trust.
- Everything was run on one Apple-silicon laptop at about 14 tokens per second.

## Licence

Code: MIT (see `LICENSE`). Paper, article and figures: CC BY 4.0.

## Citing

Bourgeois, D. (2026). *Installed, not trained: plugging programs into a model's weights*. Zenodo. https://doi.org/10.5281/zenodo.24570919

See also `CITATION.cff`.
