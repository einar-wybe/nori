import sys
sys.path.insert(0, r"D:\Einar\Programmering2026\tenki-ting\forskning\zero-knowledge-llm\nori\scripts")
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
words = ['altså','deretter','derfor','dermed','dvs','endelig','ettersom',
         'fordi','følgelig','først','imidlertid','likevel','således','videre']
for w in words:
    for variant in (" " + w, " " + w.capitalize()):
        ids = tok.encode(variant, add_special_tokens=False)
        pieces = [tok.decode([i]) for i in ids]
        print(f"{variant!r:18} -> ids {ids}  pieces {pieces}")
    print()
