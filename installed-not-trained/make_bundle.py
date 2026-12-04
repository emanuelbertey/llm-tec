"""Assemble the archive for Zenodo (and the source upload for arXiv).

    uv run python make_bundle.py

Writes to dist/:
  installed-not-trained-<version>.zip      code, patches, results, paper source, article snapshot
  installed-not-trained-arxiv.tar.gz       main.tex and figures, flat, as arXiv wants them
  installed-not-trained.pdf                the paper, if paper/main.pdf has been built
"""
import glob
import json
import os
import shutil
import tarfile
import zipfile

VERSION = json.load(open(".zenodo.json"))["version"]
NAME = f"installed-not-trained-{VERSION}"

INCLUDE = [
    "README.md", "LICENSE", "CITATION.cff", ".zenodo.json", "pyproject.toml", "uv.lock",
    "*.py", "*.sh", "programs/*.py", "src/**/*.py",
    "patches/*.safetensors",
    "data/night/*.json", "data/night/*.log", "data/*.json", "data/*.log", "data/*.txt",
    "data/tape_alphabet.pt", "data/tape_tokens.pt", "data/port.pt", "data/explore.pt", "data/explore4.pt", "data/close_dir.pt",
    "writeup/*", "writeup/snapshot/*",
    "paper/main.tex", "paper/main.pdf", "paper/make_figures.py", "paper/figures/*.pdf",
]

os.makedirs("dist", exist_ok=True)
EXCLUDE = {"data/verify.log"}  # an early failed run; its traceback holds local paths
files = sorted({f for pattern in INCLUDE for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)} - EXCLUDE)
with zipfile.ZipFile(f"dist/{NAME}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f"{NAME}/{f}")
size = os.path.getsize(f"dist/{NAME}.zip") / 1e6
print(f"dist/{NAME}.zip: {len(files)} files, {size:.1f} MB")

with tarfile.open("dist/installed-not-trained-arxiv.tar.gz", "w:gz") as t:
    t.add("paper/main.tex", "main.tex")
    for f in sorted(glob.glob("paper/figures/*.pdf")):
        t.add(f, "figures/" + os.path.basename(f))
print("dist/installed-not-trained-arxiv.tar.gz: main.tex and", len(glob.glob("paper/figures/*.pdf")), "figures")

if os.path.exists("paper/main.pdf"):
    shutil.copy("paper/main.pdf", "dist/installed-not-trained.pdf")
    print("dist/installed-not-trained.pdf")
else:
    print("paper/main.pdf not built yet: no PDF copied")
