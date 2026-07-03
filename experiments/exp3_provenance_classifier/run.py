"""exp3: provenance classifier — native Norwegian vs translatese LLM Norwegian.

Tests whether a logistic regression on NORI per-document stylometric features
separates natively-authored Norwegian from translatese (English-shaped) LLM
Norwegian output.

POSITIVE class (label 1) = native Norwegian (Wikipedia + Gutenberg, chunked).
NEGATIVE class (label 0) = translatese LLM output (qwen25-3b/1.5b instruct,
                           qwen35-4b base).

Run with PYTHONPATH set to the venv site-packages and PYTHONIOENCODING=utf-8.
CPU only. Deterministic seed.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori")
sys.path.insert(0, str(ROOT / "scripts"))
from metrics import measure_text  # noqa: E402

SEED = 1337
random.seed(SEED)
np.random.seed(SEED)

OUTDIR = ROOT / "experiments" / "exp3_provenance_classifier"

# Target chunk size for native text, matched to the LLM output length band.
# LLM outputs measured at 64-380 words, mostly 150-300. Chunk natives to a
# similar word band so length is NOT a discriminating artefact.
TARGET_MIN_WORDS = 130
TARGET_MAX_WORDS = 320

# ---------------------------------------------------------------------------
# Load negatives: translatese LLM outputs
# ---------------------------------------------------------------------------
NEG_DIRS = [
    ROOT / "data" / "outputs" / "qwen25-3b-instruct",
    ROOT / "data" / "outputs" / "qwen25-1_5b-instruct",
    ROOT / "data" / "outputs" / "qwen35-4b-base",
]


def load_negatives() -> list[str]:
    docs = []
    for d in NEG_DIRS:
        for f in sorted(d.glob("*.txt")):
            txt = f.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            if "GENERATION ERROR" in txt:
                continue
            if len(txt.split()) < 40:  # too short to measure meaningfully
                continue
            docs.append(txt)
    return docs


# ---------------------------------------------------------------------------
# Load positives: native Norwegian, chunked to match the LLM length band
# ---------------------------------------------------------------------------
def chunk_to_band(text: str) -> list[str]:
    """Split text into chunks of TARGET_MIN..TARGET_MAX words on sentence-ish
    boundaries. Drops any final chunk below the minimum."""
    text = re.sub(r"\s+", " ", text).strip()
    # split into sentences (rough)
    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    cur: list[str] = []
    cur_words = 0
    target = random.randint(TARGET_MIN_WORDS + 20, TARGET_MAX_WORDS - 20)
    for p in parts:
        w = len(p.split())
        if w == 0:
            continue
        cur.append(p)
        cur_words += w
        if cur_words >= target:
            chunks.append(" ".join(cur))
            cur, cur_words = [], 0
            target = random.randint(TARGET_MIN_WORDS + 20, TARGET_MAX_WORDS - 20)
    if cur_words >= TARGET_MIN_WORDS:
        chunks.append(" ".join(cur))
    return chunks


def load_positives(n_target: int) -> list[str]:
    pos: list[str] = []

    # Wikipedia: many short-ish docs. Take text fields, chunk, sample.
    wiki_path = ROOT / "data" / "reference" / "wikipedia_no.jsonl"
    wiki_lines = wiki_path.read_text(encoding="utf-8", errors="replace").splitlines()
    random.shuffle(wiki_lines)
    wiki_chunks: list[str] = []
    for line in wiki_lines:
        try:
            obj = json.loads(line)
        except Exception:
            continue
        t = obj.get("text", "")
        if len(t.split()) < TARGET_MIN_WORDS:
            continue
        for c in chunk_to_band(t):
            wiki_chunks.append(c)
        if len(wiki_chunks) > n_target:  # gather a surplus to sample from
            break

    # Gutenberg: a few very long literary works; chunk them.
    gut_path = ROOT / "data" / "reference" / "gutenberg_no.jsonl"
    gut_chunks: list[str] = []
    for line in gut_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            obj = json.loads(line)
        except Exception:
            continue
        cs = chunk_to_band(obj.get("text", ""))
        # sample a handful per work to avoid one work dominating
        random.shuffle(cs)
        gut_chunks.extend(cs[:30])

    # Mix both native registers roughly evenly.
    random.shuffle(wiki_chunks)
    random.shuffle(gut_chunks)
    half = n_target // 2
    pos = wiki_chunks[:half] + gut_chunks[:half]
    # top up from whichever has surplus
    if len(pos) < n_target:
        extra = wiki_chunks[half:] + gut_chunks[half:]
        random.shuffle(extra)
        pos.extend(extra[: n_target - len(pos)])
    random.shuffle(pos)
    return pos[:n_target]


# ---------------------------------------------------------------------------
# Featurize
# ---------------------------------------------------------------------------
# Rate / ratio / distribution features only. We deliberately EXCLUDE pure
# length counts (n_chars, n_words, n_sentences, token_count, *_count) so length
# cannot be the signal. mean_sentence_length and n_words are kept ONLY for the
# leakage audit, then dropped from the model feature set.
FEATURE_FIELDS = [
    "em_dash_per_10k_chars",
    "mean_sentence_length",
    "std_sentence_length",
    "p90_sentence_length",
    "v2_violation_rate",
    "compound_integrity_rate",
    "type_token_ratio",
    "mttr_100",
    "mean_word_length",
    "content_word_ratio",
    "modal_particles_per_1k_words",
    "connectives_per_1k_words",
]


def featurize(text: str) -> dict | None:
    m = measure_text(text, lang="nb")
    if m.n_words < 40:
        return None
    row = {f: float(getattr(m, f)) for f in FEATURE_FIELDS}
    row["_n_words"] = float(m.n_words)  # for leakage audit only
    return row


def main():
    negatives = load_negatives()
    print(f"[load] negatives (LLM outputs): {len(negatives)}", flush=True)

    # Balanced classes: match positive count to negative count.
    n_pos = len(negatives)
    positives = load_positives(n_pos)
    print(f"[load] positives (native, chunked): {len(positives)}", flush=True)

    rows = []
    labels = []
    nwords = []
    src = []
    for grp, label, name in ((positives, 1, "native"), (negatives, 0, "translatese")):
        kept = 0
        for t in grp:
            r = featurize(t)
            if r is None:
                continue
            nwords.append(r.pop("_n_words"))
            rows.append([r[f] for f in FEATURE_FIELDS])
            labels.append(label)
            src.append(name)
            kept += 1
        print(f"[featurize] {name}: kept {kept}", flush=True)

    X = np.array(rows, dtype=float)
    y = np.array(labels, dtype=int)
    nwords = np.array(nwords)
    print(f"[matrix] X shape {X.shape}, positives={int(y.sum())}, negatives={int((1-y).sum())}", flush=True)
    print(f"[length] native words mean={nwords[y==1].mean():.0f} median={np.median(nwords[y==1]):.0f} | "
          f"translatese words mean={nwords[y==0].mean():.0f} median={np.median(nwords[y==0]):.0f}", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
    from sklearn.metrics import classification_report, roc_auc_score

    def build():
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # --- main model on all rate/ratio/distribution features ---
    aucs = cross_val_score(build(), X, y, cv=cv, scoring="roc_auc")
    print("\n=== MAIN MODEL (all NORI rate/ratio/dist features) ===")
    print(f"features: {FEATURE_FIELDS}")
    print(f"5-fold CV ROC-AUC: mean={aucs.mean():.4f} std={aucs.std():.4f}  folds={np.round(aucs,4).tolist()}")

    y_pred = cross_val_predict(build(), X, y, cv=cv)
    print("\nClassification report (0.5 threshold, cross-val predictions):")
    print(classification_report(y, y_pred, target_names=["translatese", "native"], digits=3))

    # --- coefficients on standardized features (fit on full data) ---
    pipe = build().fit(X, y)
    coefs = pipe.named_steps["logisticregression"].coef_[0]
    # positive coef => pushes toward label 1 (native); negative => translatese
    order = np.argsort(-np.abs(coefs))
    print("=== Feature coefficients (standardized; + = native, - = translatese) ===")
    for i in order:
        print(f"  {FEATURE_FIELDS[i]:>32s}: {coefs[i]:+.3f}")

    # --- leakage audit ---------------------------------------------------
    print("\n=== LEAKAGE AUDIT ===")
    # (a) single-feature AUC for each feature (univariate separability)
    print("Univariate ROC-AUC per feature (how much one feature alone separates):")
    uni = []
    for j, f in enumerate(FEATURE_FIELDS):
        a = roc_auc_score(y, X[:, j])
        a = max(a, 1 - a)  # direction-agnostic
        uni.append((a, f))
    for a, f in sorted(uni, reverse=True):
        print(f"  {f:>32s}: {a:.3f}")

    # (b) does raw document length alone separate? (the classic leak)
    len_auc = roc_auc_score(y, nwords)
    len_auc = max(len_auc, 1 - len_auc)
    print(f"\nDocument length (n_words) univariate ROC-AUC: {len_auc:.3f}")

    # (c) refit dropping the single strongest univariate feature
    top_a, top_f = max(uni)
    drop_idx = FEATURE_FIELDS.index(top_f)
    keep = [i for i in range(len(FEATURE_FIELDS)) if i != drop_idx]
    aucs_drop = cross_val_score(build(), X[:, keep], y, cv=cv, scoring="roc_auc")
    print(f"\nDropping strongest single feature ('{top_f}', uni-AUC={top_a:.3f}):")
    print(f"  refit 5-fold CV ROC-AUC: mean={aucs_drop.mean():.4f} std={aucs_drop.std():.4f}")

    # save a compact summary
    summary = {
        "n_native": int(y.sum()),
        "n_translatese": int((1 - y).sum()),
        "features": FEATURE_FIELDS,
        "cv_auc_mean": float(aucs.mean()),
        "cv_auc_std": float(aucs.std()),
        "cv_auc_folds": np.round(aucs, 4).tolist(),
        "coefficients": {FEATURE_FIELDS[i]: float(coefs[i]) for i in range(len(FEATURE_FIELDS))},
        "univariate_auc": {f: float(a) for a, f in uni},
        "length_univariate_auc": float(len_auc),
        "drop_strongest_feature": top_f,
        "cv_auc_after_drop_mean": float(aucs_drop.mean()),
        "cv_auc_after_drop_std": float(aucs_drop.std()),
    }
    (OUTDIR / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {OUTDIR / 'results.json'}")


if __name__ == "__main__":
    main()
