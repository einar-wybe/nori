"""Byte-level verification of candidate Project Gutenberg IDs.

Downloads each candidate, strips the PG header/footer, and prints:
- First ~600 chars of body
- Word-frequency check against Norwegian function words (er, og, det, paa, ikke, han, var, til, av, en, men, som, har, jeg)
  vs English (the, and, of, to, a, in, that, is, it, was, for, with, he)
- A verdict per file.

The point is: do not trust the title in the search result; trust only what the
file actually contains.
"""
from __future__ import annotations

import re
import urllib.request
from collections import Counter

CANDIDATES = [
    ("30027", "Knut Hamsun",       "Sult"),
    ("43724", "Knut Hamsun",       "Markens grode, Forste del"),
    ("43725", "Knut Hamsun",       "Markens grode, Anden del"),
    ("13041", "Henrik Ibsen",      "Vildanden"),
    ("16665", "Henrik Ibsen",      "Catilina"),
    ("15669", "Henrik Ibsen",      "Fru Inger til Ostraat"),
    ("32245", "Sigrid Undset",     "Jenny"),
    ("12844", "Henrik Wergeland",  "Den engelske Lods"),
]

NO_FUNCWORDS = {"er", "og", "det", "paa", "på", "ikke", "ikkje", "han",
                "var", "til", "av", "en", "et", "men", "som", "har",
                "jeg", "eg", "de", "vi", "ham", "henne", "ham", "ein",
                "ei", "med", "for", "men", "noe", "noko"}
EN_FUNCWORDS = {"the", "and", "of", "to", "a", "in", "that", "is", "it",
                "was", "for", "with", "he", "she", "they", "be", "this",
                "have", "had", "her", "his", "but", "not"}


def fetch(gid: str) -> str | None:
    for url in [
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}.txt",
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
    ]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nori-verify/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            for enc in ("utf-8", "iso-8859-1", "windows-1252"):
                try:
                    text = data.decode(enc)
                    return text
                except UnicodeDecodeError:
                    continue
        except Exception:
            continue
    return None


def strip_pg(text: str) -> str:
    s = text.find("*** START OF")
    e = text.find("*** END OF")
    if s >= 0:
        text = text[text.find("\n", s) + 1:]
    if e >= 0:
        text = text[: text.rfind("\n", 0, e)]
    return text.strip()


def funcword_score(body: str) -> tuple[float, float, list[tuple[str, int]]]:
    words = re.findall(r"[A-Za-zæøåÆØÅäöÄÖéèáàíìóòúù]+", body.lower())
    if not words:
        return 0.0, 0.0, []
    counter = Counter(words[:5000])
    no_hits = sum(c for w, c in counter.items() if w in NO_FUNCWORDS)
    en_hits = sum(c for w, c in counter.items() if w in EN_FUNCWORDS)
    total = sum(counter.values())
    return no_hits / total, en_hits / total, counter.most_common(15)


def main():
    for gid, author, title in CANDIDATES:
        print(f"\n=== PG {gid}  ({author} - {title}) ===")
        raw = fetch(gid)
        if raw is None:
            print("  FAILED to download")
            continue
        body = strip_pg(raw)
        print(f"  total chars: {len(body):,}")
        print(f"  first 400 chars: {body[:400]!r}")
        no_share, en_share, top = funcword_score(body)
        verdict = "OK Norwegian" if no_share > en_share and no_share > 0.04 else (
            "ENGLISH" if en_share > no_share and en_share > 0.04 else "UNCLEAR")
        print(f"  funcword shares: NO={no_share:.3f}  EN={en_share:.3f}  -> {verdict}")
        print(f"  top tokens: {top[:10]}")


if __name__ == "__main__":
    main()
