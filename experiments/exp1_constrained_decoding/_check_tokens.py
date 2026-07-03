import sys
sys.path.insert(0, r"D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori\scripts")
sys.path.insert(0, r"D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori\experiments\exp1_constrained_decoding")
from metrics import BOKMAAL
from transformers import AutoTokenizer
from connective_processor import build_connective_token_ids
import collections

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
b = build_connective_token_ids(tok, BOKMAAL.explicit_connectives)
print("first_words:", sorted(b["first_words"]))
print("n start_ids:", len(b["start_ids"]))
by_word = collections.defaultdict(list)
for tid, w in b["start_ids"].items():
    by_word[w].append(tok.decode([tid]))
for w in sorted(by_word):
    print(f"  {w!r}: {by_word[w][:6]}")
