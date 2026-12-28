"""Collect a modest sample of real Early Brahmi estampages + transliterations
from db.inscriptions.lk (Sri Lanka Inscriptions / IAHS) for training v2.

Source: https://db.inscriptions.lk/  (1,500+ Brahmi inscriptions, estampage
rubbings with transliterations and translations). We take a spaced sample,
one request at a time with a pause, and cache everything so re-runs resume.
Please keep the pause in place and credit the source if you redistribute.
"""
import html
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "real_raw")
UA = {"User-Agent": "sel-lipi-model research (personal ML project; contact via inscriptions.lk sample)"}


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def parse_page(page_html):
    title = re.search(r"<title>Inscription #?([^<]+?) -", page_html)
    number = title.group(1).strip() if title else None
    img = re.search(r'src="(https://db\.inscriptions\.lk/public/uploads/estampage/[^"]+)"', page_html)
    # first inscription-text block is the transliteration
    block = re.search(r'iahs-inscription-text"[^>]*>(.*?)</div>', page_html, re.S)
    translit = None
    if block:
        text = re.sub(r"<[^>]+>", " ", block.group(1))
        translit = re.sub(r"\s+", " ", html.unescape(text)).strip()
    return number, (img.group(1) if img else None), translit


def main(start=41, stop=1300, step=9):
    os.makedirs(OUT, exist_ok=True)
    meta_path = os.path.join(OUT, "metadata.jsonl")
    done = set()
    if os.path.exists(meta_path):
        for line in open(meta_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
                # only skip if the image is actually present (the shipped
                # zip contains metadata but not the source images)
                if os.path.exists(os.path.join(OUT, rec.get("image", ""))):
                    done.add(rec["internal_id"])
            except Exception:
                pass
    with open(meta_path, "a", encoding="utf-8") as meta:
        for internal_id in range(start, stop, step):
            if internal_id in done:
                continue
            try:
                page = fetch(f"https://db.inscriptions.lk/inscription/{internal_id}").decode("utf-8", "ignore")
                number, img_url, translit = parse_page(page)
                if not number or not img_url or not translit:
                    print(internal_id, "skip (no image/transliteration)", flush=True)
                    continue
                fname = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(img_url))
                fpath = os.path.join(OUT, fname)
                if not os.path.exists(fpath):
                    time.sleep(0.4)
                    with open(fpath, "wb") as f:
                        f.write(fetch(img_url))
                rec = {"internal_id": internal_id, "number": number,
                       "image": fname, "transliteration": translit,
                       "source": f"https://db.inscriptions.lk/inscription/{internal_id}"}
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                meta.flush()
                print(internal_id, "#"+number, translit[:70], flush=True)
            except Exception as e:
                print(internal_id, "error", e, flush=True)
            time.sleep(0.4)


if __name__ == "__main__":
    import sys
    # optional: collect_real.py [start] [stop] [step]
    args = [int(a) for a in sys.argv[1:4]]
    main(*args)
