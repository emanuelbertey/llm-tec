"""Assemble the article from its parts. Writes the page to publish and a local preview with a document skeleton."""
import json, os, urllib.parse
OUT = "/private/tmp/claude-501/-Users-dtsbourg-code-personal/01b4b180-960c-4563-8b75-3023b5112484/scratchpad/article"
os.makedirs(OUT, exist_ok=True)
alpha = json.load(open("alphabets.json")); host = json.load(open("host_attempts.json")); w = json.load(open("article_data.json"))
start = [r for r in json.load(open("../data/selfstart.json")) if r.get("n") == 3]
night = {"cost": json.load(open("../data/night/cost.json")), "launch": [{k: v for k, v in r.items() if k != "answers"} for r in json.load(open("../data/night/launch.json"))],
         "multi": json.load(open("../data/night/multilingual.json")) if os.path.exists("../data/night/multilingual.json") else None}
chars = sorted({row[3] for k in ("hanoi", "rule110", "adder") for row in alpha[k]} | {alpha["halt"]})
noto = ["Noto Sans", "Noto Sans KR", "Noto Sans Georgian", "Noto Sans Armenian", "Noto Sans Hebrew", "Noto Sans Thai", "Noto Sans Ethiopic", "Noto Sans Tamil", "Noto Sans Devanagari", "Noto Sans Arabic", "Noto Sans Bengali"]
fonts = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap">\n'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?' + "&".join("family=" + f.replace(" ", "+") for f in noto) + "&text=" + urllib.parse.quote("".join(chars)) + '&display=swap">\n')
data = "const DATA = " + json.dumps({"alpha": alpha, "host": host, "w": w, "start": start, "night": night}, ensure_ascii=False, separators=(",", ":")) + ";"
page = ("<title>Programs Installed in Weights</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n" + fonts +
        "<style>\n" + open("style.css").read() + "</style>\n" + open("body.html").read() +
        "<script>\n" + data + "\n" + open("engine.js").read() + open("head.js").read() + "</script>\n<script>\n" + open("figs.js").read() + "</script>\n")
open(OUT + "/programs-installed-in-weights.html", "w").write(page)
open(OUT + "/preview.html", "w").write('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>' + page + "</body></html>")
print(len(page), "bytes")
