"""Acquire the native-Norwegian reference corpus for NORI.

Two sources, both openly licensed:

1. Norwegian Wikipedia (parquet, 2023-11-01 snapshot via wikimedia/wikipedia).
   We sample articles 1500 to 6000 chars long (avoiding stubs and very long
   technical articles) for a stable, varied baseline of editorially-edited
   modern Norwegian. License: CC-BY-SA-4.0.

2. Project Gutenberg Norwegian literature (a few classic novels). These are
   indisputably native Norwegian, predating any digital translation pipeline,
   and provide stylistic variety for the literary register. License: public
   domain.

Note on caveats (documented in the paper): Norwegian Wikipedia has some
articles that are translated from English. Translation drift is partially
mitigated by the editorial process Wikipedia articles go through, but is not
zero. The Gutenberg subset is unambiguously native but stylistically older
than modern editorial Norwegian. Future work could substitute the National
Library of Norway's bokhylla.no archive (more recent native literature) under
a research license.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
from _repro import seed_all, hash_file, project_root  # noqa: E402

ROOT = project_root()
REF_DIR = ROOT / "data" / "reference"
REF_DIR.mkdir(parents=True, exist_ok=True)


def acquire_wikipedia(lang: str = "nb",
                      n_articles: int = 1500,
                      min_chars: int = 1500,
                      max_chars: int = 6000) -> dict:
    """Stream Norwegian Wikipedia and sample medium-length articles.

    lang = "nb" pulls Norwegian Bokmaal Wikipedia (config 20231101.no).
    lang = "nn" pulls Norwegian Nynorsk Wikipedia (config 20231101.nn).
    """
    config_map = {"nb": "20231101.no", "nn": "20231101.nn"}
    file_suffix = {"nb": "no", "nn": "nn"}
    if lang not in config_map:
        raise ValueError(f"Unknown lang code {lang!r}. Use 'nb' or 'nn'.")
    cfg = config_map[lang]
    suffix = file_suffix[lang]

    from datasets import load_dataset
    print(f"  streaming wikimedia/wikipedia {cfg}, sampling up to {n_articles} articles...")
    ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
    out_path = REF_DIR / f"wikipedia_{suffix}.jsonl"
    n = 0
    seen = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            seen += 1
            text = (row.get("text") or "").strip()
            if not (min_chars <= len(text) <= max_chars):
                continue
            f.write(json.dumps({
                "id": row.get("id"),
                "title": row.get("title"),
                "text": text,
                "source": f"wikipedia_{suffix}",
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"    {n} articles selected (scanned {seen})")
            if n >= n_articles:
                break
    print(f"  wikipedia_{suffix}: {n} articles in length window {min_chars}-{max_chars}")
    return {
        "license": "CC-BY-SA-4.0",
        "source": f"wikimedia/wikipedia {cfg}",
        "config": {"min_chars": min_chars, "max_chars": max_chars,
                   "n_target": n_articles, "n_actual": n},
        "file": str(out_path.relative_to(ROOT)),
        "sha256": hash_file(out_path),
    }


# Project Gutenberg Norwegian: direct download of plain-text editions of
# canonical Norwegian works. Public domain.
#
# IDs below were byte-verified on 2026-05-26 via a Norwegian/English
# function-word share check (see scripts/_verify_pg_ids.py in the v2.1.1
# release notes). The v0.1 through v2.0 release shipped five IDs that
# resolved to unrelated English/French/Greek texts; v2.1.0 disabled this
# branch entirely; v2.1.1 restores it with verified IDs and a
# content-language assertion that fails loudly if a future PG-side
# reassignment ever breaks this again.
GUTENBERG_TEXTS: list[tuple[str, str, str, str]] = [
    # (gutenberg_id, author, title, encoding)
    ("30027", "Knut Hamsun",      "Sult",                          "utf-8"),
    ("43724", "Knut Hamsun",      "Markens grode, Forste del",     "utf-8"),
    ("43725", "Knut Hamsun",      "Markens grode, Anden del",      "utf-8"),
    ("13041", "Henrik Ibsen",     "Vildanden",                     "utf-8"),
    ("16665", "Henrik Ibsen",     "Catilina",                      "utf-8"),
    ("15669", "Henrik Ibsen",     "Fru Inger til Ostraat",         "utf-8"),
    ("32245", "Sigrid Undset",    "Jenny",                         "utf-8"),
    ("12844", "Henrik Wergeland", "Den engelske Lods",             "utf-8"),
]


# Norwegian / English function-word vocabularies for the content-language
# assertion. Bokmaal, Nynorsk, and older Dano-Norwegian forms are all included
# under NO_FUNCWORDS so historical PG editions still pass.
NO_FUNCWORDS = frozenset({
    "er", "og", "det", "paa", "på", "ikke", "ikkje", "han", "var", "til",
    "av", "en", "et", "men", "som", "har", "jeg", "eg", "de", "vi", "ham",
    "henne", "ein", "ei", "med", "for", "noe", "noko", "den", "mig", "at",
    "naar", "naer", "af",
})
EN_FUNCWORDS = frozenset({
    "the", "and", "of", "to", "a", "in", "that", "is", "it", "was", "for",
    "with", "he", "she", "they", "be", "this", "have", "had", "her", "his",
    "but", "not", "as", "are", "from", "by", "on", "at",
})


def _assert_norwegian(text: str, gid: str, sample_words: int = 5000) -> None:
    """Fail loudly if a downloaded reference text isn't Norwegian.

    The bug v2.1.0 fixed was a silent one: PG returned non-Norwegian content
    under the labeled IDs and the rest of the pipeline aggregated it into the
    NB baseline as if it were native Norwegian. This assertion runs at acquire
    time and refuses to write the JSONL if the share of Norwegian function
    words is not at least 4x the English share AND at least 4% of total
    tokens. Tuned against the v2.1.1 verified panel; thresholds are loose
    enough to accept older Dano-Norwegian (Wergeland's Den engelske Lods
    landed at NO=0.169, EN=0.015 in verification).
    """
    import re
    words = re.findall(r"[A-Za-zæøåÆØÅäöÄÖéèáàíìóòúù]+", text.lower())[:sample_words]
    if not words:
        raise ValueError(f"PG {gid}: no words found in body")
    no_hits = sum(1 for w in words if w in NO_FUNCWORDS)
    en_hits = sum(1 for w in words if w in EN_FUNCWORDS)
    no_share = no_hits / len(words)
    en_share = en_hits / len(words)
    if no_share < 0.04 or no_share < 4 * en_share:
        raise ValueError(
            f"PG {gid} failed Norwegian content check: "
            f"NO_funcword_share={no_share:.3f}, EN_funcword_share={en_share:.3f}. "
            f"Refusing to write reference. First 200 chars of body: "
            f"{text[:200]!r}"
        )


def acquire_gutenberg() -> dict:
    """Download a handful of canonical native-Norwegian literary texts.

    Each downloaded body runs through `_assert_norwegian` before being
    written to the reference JSONL. If any file fails the language check
    (e.g. because PG reassigned an ID to a non-Norwegian work), this
    function raises rather than silently writing foreign content. See
    GUTENBERG_TEXTS comment for the v2.1.1 history.
    """
    if not GUTENBERG_TEXTS:
        print("  gutenberg: skipped (GUTENBERG_TEXTS is empty)")
        return {
            "license": "Public domain",
            "source": "Project Gutenberg",
            "files": [],
            "output": None,
            "sha256": None,
            "n_works": 0,
        }
    out_path = REF_DIR / "gutenberg_no.jsonl"
    files: list[dict] = []
    n_total = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for gid, author, title, enc in GUTENBERG_TEXTS:
            for url_tpl in [
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}.txt",
                f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
            ]:
                try:
                    req = urllib.request.Request(
                        url_tpl, headers={"User-Agent": "norskhets-bench/0.1"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = r.read()
                    text = data.decode(enc, errors="replace")
                    # Strip Gutenberg header/footer
                    start = text.find("*** START OF")
                    end = text.find("*** END OF")
                    if start >= 0:
                        text = text[text.find("\n", start) + 1:]
                    if end >= 0:
                        text = text[: text.rfind("\n", 0, end)]
                    text = text.strip()
                    # Content-language assertion (v2.1.1). Refuses to write
                    # non-Norwegian text into the reference corpus.
                    _assert_norwegian(text, gid)
                    f.write(json.dumps({
                        "id": f"gutenberg_{gid}",
                        "title": title,
                        "author": author,
                        "text": text,
                        "source": "gutenberg",
                    }, ensure_ascii=False) + "\n")
                    files.append({"gid": gid, "author": author, "title": title,
                                  "url": url_tpl, "chars": len(text)})
                    n_total += 1
                    print(f"  gutenberg {gid} {author}: {len(text):,} chars")
                    break
                except (urllib.error.URLError, urllib.error.HTTPError,
                        TimeoutError, ConnectionError) as e:
                    # Network-only retries. Anything else (e.g. the
                    # Norwegian-content assertion) propagates so a misbehaving
                    # PG ID can't silently land in the reference corpus.
                    continue
            else:
                print(f"  gutenberg {gid} {author}: failed all URL candidates")
    return {
        "license": "Public domain",
        "source": "Project Gutenberg",
        "files": files,
        "output": str(out_path.relative_to(ROOT)),
        "sha256": hash_file(out_path) if out_path.exists() else None,
        "n_works": n_total,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("nb", "nn", "both"), default="both",
                    help="Which language to acquire ('nb' Bokmaal, 'nn' Nynorsk, "
                         "or 'both' for the full NORI v1 reference set).")
    args = ap.parse_args()

    seed_all(42)
    print(f"NORI reference-corpus acquisition (lang={args.lang})\n")

    manifest: dict = {}

    langs = ("nb", "nn") if args.lang == "both" else (args.lang,)

    for lang in langs:
        label = "Bokmaal" if lang == "nb" else "Nynorsk"
        print(f"[wiki/{lang}] Norwegian {label} Wikipedia")
        wiki = acquire_wikipedia(lang=lang, n_articles=1500)
        suffix = "no" if lang == "nb" else "nn"
        manifest[f"wikipedia_{suffix}"] = wiki
        print()

    if args.lang in ("nb", "both"):
        print("[gutenberg] Project Gutenberg Norwegian classics (Bokmaal/literary)")
        gut = acquire_gutenberg()
        manifest["gutenberg_no"] = gut
        print()

    with open(REF_DIR / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Manifest written: {REF_DIR / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
