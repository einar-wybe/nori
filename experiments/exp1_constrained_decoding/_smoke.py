import sys, time
from pathlib import Path
import torch, yaml
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          LogitsProcessorList)

EXP_DIR = Path(__file__).resolve().parent
NORI = EXP_DIR.parent.parent
sys.path.insert(0, str(NORI / "scripts"))
sys.path.insert(0, str(EXP_DIR))
from metrics import BOKMAAL, measure_text
from connective_processor import (ConnectivePenaltyProcessor,
                                   build_connective_sequences)
import run_experiment as R

tok = AutoTokenizer.from_pretrained(R.MODEL_ID)
seqs, triggers = build_connective_sequences(tok, BOKMAAL.explicit_connectives)
print("trigger words:", sorted(triggers))
print("n sequences:", len(seqs))
for s in seqs:
    print("  ", s, [tok.decode([i]) for i in s])

device = "cuda"
model = AutoModelForCausalLM.from_pretrained(
    R.MODEL_ID, torch_dtype=torch.bfloat16, device_map=device).eval()

prompts = R.load_prompts()
p = prompts[0]  # ed01
enc = R.build_inputs(tok, p["text"], device)
plen = enc["input_ids"].shape[1]

t0 = time.time()
base = R.generate(model, tok, enc, None)
print(f"\nBASELINE ({time.time()-t0:.0f}s):\n{base[:600]}")
m = measure_text(base, lang="nb")
print(f"\nbaseline conn/1k = {m.connectives_per_1k_words}  words={m.n_words}")

proc = ConnectivePenaltyProcessor(tok, BOKMAAL.explicit_connectives,
                                  prompt_len=plen, native_rate=4.256,
                                  margin=0.0, lam=6.0)
t0 = time.time()
con = R.generate(model, tok, enc, LogitsProcessorList([proc]))
print(f"\nCONSTRAINED lam=6 ({time.time()-t0:.0f}s):\n{con[:600]}")
m2 = measure_text(con, lang="nb")
print(f"\nconstrained conn/1k = {m2.connectives_per_1k_words}  words={m2.n_words}")
print(f"penalized_steps={proc.n_penalized_steps} completions_blocked={proc.n_completions_blocked}")
