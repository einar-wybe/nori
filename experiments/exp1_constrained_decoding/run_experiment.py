"""Run harness for exp1: NORI-axis-guided constrained decoding.

Generates the 25 NB prompts under three conditions:
  - baseline (no logits processor)
  - constrained lam=3.0
  - constrained lam=6.0
Saves outputs to <condition>_outputs/<id>.txt, then scores every condition
against the native baseline and prints axis-by-axis + composite tables.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, LogitsProcessorList)

EXP_DIR = Path(__file__).resolve().parent
NORI = EXP_DIR.parent.parent  # .../nori
sys.path.insert(0, str(NORI / "scripts"))
sys.path.insert(0, str(EXP_DIR))

from metrics import (measure_text, aggregate, score, CorpusMetrics,  # noqa
                     BOKMAAL)
from connective_processor import ConnectivePenaltyProcessor  # noqa

# Re-test on a model that ACTUALLY overshoots connectives. Qwen2.5-1.5B
# undershoots (2.03/1k vs native 4.26), so the penalty never fired. Borealis-12B
# overshoots (eksplisittering 0.27 in the v2.1.1 panel), which is the regime the
# processor is designed to correct.
MODEL_ID = "NbAiLab/borealis-12b-instruct-preview"
QUANTIZE_4BIT = True  # 12B in nf4 fits the 16 GB GPU
SYSTEM_PROMPT = ("Du er en dyktig norsk skribent. Svar paa norsk bokmaal. "
                 "Skriv naturlig, idiomatisk norsk i hverdagsregister, ikke "
                 "stiv oversettelses-norsk.")
NATIVE_RATE = 4.256  # from baseline_native.json _combined
MAX_NEW_TOKENS = 512
LAMBDAS = [6.0, 10.0]


def load_prompts():
    with open(NORI / "configs" / "prompts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["prompts"]


def load_native() -> CorpusMetrics:
    import json
    with open(NORI / "results" / "baseline_native.json", encoding="utf-8") as f:
        rec = json.load(f)
    base = rec["results"]["_combined"]
    cm = CorpusMetrics()
    for k, v in base.items():
        if hasattr(cm, k):
            setattr(cm, k, v)
    return cm


def build_inputs(tokenizer, prompt_text, device):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(device)
    return enc


@torch.no_grad()
def generate(model, tokenizer, enc, processors=None):
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id,
        logits_processor=processors,
    )
    gen_ids = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def run_condition(model, tokenizer, prompts, device, lam):
    """lam=None -> baseline. Returns dict id->text and writes files."""
    cond = "baseline" if lam is None else f"constrained_lam{lam:g}"
    out_dir = EXP_DIR / (f"{cond}_outputs")
    out_dir.mkdir(exist_ok=True)
    texts = {}
    t0 = time.time()
    for p in prompts:
        enc = build_inputs(tokenizer, p["text"], device)
        prompt_len = enc["input_ids"].shape[1]
        procs = None
        if lam is not None:
            proc = ConnectivePenaltyProcessor(
                tokenizer, BOKMAAL.explicit_connectives,
                prompt_len=prompt_len, native_rate=NATIVE_RATE,
                margin=0.0, lam=lam)
            procs = LogitsProcessorList([proc])
        text = generate(model, tokenizer, enc, procs)
        texts[p["id"]] = text
        (out_dir / f"{p['id']}.txt").write_text(text, encoding="utf-8")
        print(f"  [{cond}] {p['id']}: {len(text.split())} words")
    print(f"  -> {cond} done in {time.time()-t0:.0f}s, saved to {out_dir}")
    return cond, texts


def score_condition(texts, native):
    metrics = []
    for t in texts.values():
        if len(t) < 50:
            continue
        metrics.append(measure_text(t, lang="nb"))
    cm = aggregate(metrics)
    sc = score(cm, native)
    return cm, sc


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    load_kwargs = dict(torch_dtype=torch.bfloat16)
    if QUANTIZE_4BIT:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    model.eval()

    prompts = load_prompts()
    native = load_native()
    print(f"Native connectives/1k: {native.connectives_per_1k_words}")
    print(f"Loaded {len(prompts)} prompts.\n")

    results = {}  # cond -> (cm, sc)

    # Baseline
    cond, texts = run_condition(model, tokenizer, prompts, device, lam=None)
    results[cond] = score_condition(texts, native)

    # Constrained
    for lam in LAMBDAS:
        cond, texts = run_condition(model, tokenizer, prompts, device, lam=lam)
        results[cond] = score_condition(texts, native)

    # Report
    print("\n" + "=" * 78)
    print("RESULTS (scored against native baseline, connectives/1k ="
          f" {native.connectives_per_1k_words})")
    print("=" * 78)
    hdr = (f"{'condition':22} {'conn/1k':>8} {'eksplis':>8} {'normal':>8} "
           f"{'forenk':>8} {'utjevn':>8} {'interf':>8} {'NORI':>7}")
    print(hdr)
    print("-" * len(hdr))
    for cond, (cm, sc) in results.items():
        print(f"{cond:22} {cm.connectives_per_1k_words:8.3f} "
              f"{sc.explicitation:8.3f} {sc.normalization:8.3f} "
              f"{sc.simplification:8.3f} {sc.levelling_out:8.3f} "
              f"{sc.interference:8.3f} {sc.nori_score:7.2f}")

    # Deltas vs baseline
    b_cm, b_sc = results["baseline"]
    print("\nDELTAS vs baseline (eksplisittering axis, NORI composite):")
    for cond, (cm, sc) in results.items():
        if cond == "baseline":
            continue
        d_eks = sc.explicitation - b_sc.explicitation
        d_nori = sc.nori_score - b_sc.nori_score
        print(f"  {cond:22} d_eksplisittering={d_eks:+.3f}  "
              f"d_NORI={d_nori:+.2f}  (conn/1k {b_cm.connectives_per_1k_words:.2f}"
              f" -> {cm.connectives_per_1k_words:.2f})")

    import json
    summary = {
        "model": MODEL_ID, "native_rate": NATIVE_RATE,
        "conditions": {
            cond: {
                "connectives_per_1k_words": cm.connectives_per_1k_words,
                "n_documents": cm.n_documents,
                "score": {
                    "explicitation": sc.explicitation,
                    "normalization": sc.normalization,
                    "simplification": sc.simplification,
                    "levelling_out": sc.levelling_out,
                    "interference": sc.interference,
                    "nori_score": sc.nori_score,
                    "composite": sc.composite,
                    "nori_min": sc.nori_min,
                    "nori_g": sc.nori_g,
                },
            } for cond, (cm, sc) in results.items()
        },
    }
    (EXP_DIR / "results_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSummary saved: {EXP_DIR / 'results_summary.json'}")


if __name__ == "__main__":
    main()
