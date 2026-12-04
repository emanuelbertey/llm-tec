"""Download plain-text Wikipedia articles in the twelve scripts the tapes borrow letters from, for a multilingual
cost test. One article per language (the one on the Moon), found through the English article's language links.
Text only, saved under data/wiki/. Wikipedia text is CC BY-SA; it is used here as test input and not redistributed."""
import json
import urllib.parse
import urllib.request

LANGS = {"ko": "Hangul", "ka": "Georgian", "hy": "Armenian", "he": "Hebrew", "th": "Thai", "am": "Ethiopic", "ta": "Tamil", "hi": "Devanagari", "ar": "Arabic", "el": "Greek", "ru": "Cyrillic", "bn": "Bengali"}
UA = {"User-Agent": "weights-experiment/0.1 (local research script)"}


def get(lang, **params):
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({"format": "json", "action": "query", **params})
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return json.load(r)


links = {}
cont = {}
while True:
    d = get("en", prop="langlinks", titles="Moon", lllimit="500", **cont)
    for page in d["query"]["pages"].values():
        for l in page.get("langlinks", []):
            links[l["lang"]] = l["*"]
    if "continue" not in d:
        break
    cont = d["continue"]
for lang, script in LANGS.items():
    title = links.get(lang)
    if not title:
        print(lang, "no article found"); continue
    d = get(lang, prop="extracts", explaintext="1", titles=title)
    text = next(iter(d["query"]["pages"].values())).get("extract", "")[:12000]
    open(f"data/wiki/{lang}.txt", "w").write(text)
    print(f"{lang} ({script}): {len(text)} characters saved")
