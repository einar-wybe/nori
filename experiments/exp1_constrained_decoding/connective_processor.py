"""LogitsProcessor that penalizes explicit-connective tokens when the running
connective density exceeds the native Norwegian rate.

Reuses NORI's own Bokmaal connective lexicon (metrics.BOKMAAL.explicit_connectives)
so the intervention and the measurement are consistent.

KEY DESIGN PROBLEM AND SOLUTION
-------------------------------
The over-produced single-word Norwegian connectives ("derfor", "imidlertid",
"likevel", "dermed", "ettersom", "fordi", "således", "følgelig", "videre",
"deretter", "altså", "endelig", "først") are all MULTI-TOKEN under Qwen's BPE,
and their first subword token is shared with unrelated words:

    " derfor"  -> [' der', 'for']      (" der" also begins "der", "derav", ...)
    " fordi"   -> [' for', 'di']       (" for" is the preposition/conjunction)
    " således" -> [' så', 'led', 'es'] (" så" is "so/then")

So we cannot safely penalize the FIRST token. Instead we use a token-sequence
trie: for each connective we precompute its exact token-id sequence (lowercase
and capitalized, with the leading-space convention). At each generation step we
check whether the tail of the already-generated sequence exactly matches the
PREFIX of some connective sequence; if so, we penalize the specific token that
would EXTEND/COMPLETE that connective. This pulls probability mass away from
finishing a connective the model has started, without touching the many benign
words that share the same first subword.

We also EXCLUDE multi-word connectives whose first word is a common function
word (" for eksempel", " i tillegg", " det vil si", " med andre ord",
" på den ene side", " til slutt", " som følge av", "f.eks"). Their first word
is far too frequent to gate on, and counting/penalizing them token-by-token
would wreck fluency. We bias only the unambiguous single-word connectives.

The running density we control on is the count of these single-word connective
events per 1000 generated words; it is the same quantity we bias, so the
controller is self-consistent. NORI's post-hoc score still counts the full
lexicon (incl. multi-word), so the measurement is the independent judge.
"""
from __future__ import annotations

import re
import torch
from transformers import LogitsProcessor


WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


# Multi-word / ambiguous connectives whose first word is a common function word.
# We do not gate or bias on these (see module docstring).
AMBIGUOUS_FIRST_WORDS = frozenset({
    "det", "for", "i", "med", "på", "til", "som", "f", "siden", "da",
})


def _single_word_connectives(connectives: frozenset[str]) -> set[str]:
    """Return the subset of the lexicon that are single-word and whose word is
    not a common ambiguous function word."""
    out = set()
    for c in connectives:
        words = WORD_RE.findall(c.lower())
        if len(words) == 1 and words[0] not in AMBIGUOUS_FIRST_WORDS:
            out.add(words[0])
    return out


def build_connective_sequences(tokenizer, connectives: frozenset[str]
                               ) -> tuple[list[tuple[int, ...]], set[str]]:
    """For each unambiguous single-word connective, build the token-id
    sequence(s) Qwen would use, for both lowercase and capitalized leading-space
    forms. Returns (list_of_sequences, set_of_trigger_words)."""
    trigger_words = _single_word_connectives(connectives)
    seqs: set[tuple[int, ...]] = set()
    for w in trigger_words:
        for variant in (" " + w, " " + w[:1].upper() + w[1:]):
            ids = tuple(tokenizer.encode(variant, add_special_tokens=False))
            if ids:
                seqs.add(ids)
    return sorted(seqs), trigger_words


class ConnectivePenaltyProcessor(LogitsProcessor):
    """Trie/sequence-based connective completion penalty.

    Whenever running connective density > native_rate + margin, we look at the
    tail of the generated tokens. For every connective token-sequence S of
    length L:
        - if the last (L-1) generated tokens equal S[:-1] (the connective has
          been started and only its final token remains), subtract `lam` from
          the logit of S[-1] (the completing token).
        - additionally, for length-1 sequences (rare), penalize S[0] directly.
    This biases the model away from completing a connective it has begun.

    Batch size 1 expected.
    """

    def __init__(self, tokenizer, connectives: frozenset[str],
                 prompt_len: int, native_rate: float = 4.256,
                 margin: float = 0.0, lam: float = 6.0):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.native_rate = native_rate
        self.margin = margin
        self.lam = lam

        self.sequences, self.trigger_words = build_connective_sequences(
            tokenizer, connectives)
        # Index sequences by their prefix (all but last token) for fast lookup.
        # prefix_tuple -> list of completing token ids
        self.prefix_to_completions: dict[tuple[int, ...], list[int]] = {}
        self.singletons: list[int] = []
        self.max_prefix_len = 0
        for s in self.sequences:
            if len(s) == 1:
                self.singletons.append(s[0])
            else:
                pref = s[:-1]
                self.prefix_to_completions.setdefault(pref, []).append(s[-1])
                self.max_prefix_len = max(self.max_prefix_len, len(pref))

        # Diagnostics
        self.n_penalized_steps = 0
        self.n_completions_blocked = 0

    def _running_density(self, generated_ids) -> tuple[float, int]:
        gen = generated_ids[self.prompt_len:]
        if len(gen) == 0:
            return 0.0, 0
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        words = WORD_RE.findall(text.lower())
        n_words = len(words)
        if n_words == 0:
            return 0.0, 0
        conn = sum(1 for w in words if w in self.trigger_words)
        return conn / n_words * 1000.0, n_words

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        ids_row = input_ids[0].tolist()
        density, n_words = self._running_density(ids_row)

        if n_words < 5 or density <= (self.native_rate + self.margin):
            return scores

        applied = False
        # Singleton connective tokens (if any): penalize directly.
        if self.singletons:
            idx = torch.tensor(self.singletons, dtype=torch.long,
                               device=scores.device)
            scores[:, idx] = scores[:, idx] - self.lam
            applied = True

        # Multi-token: check whether the tail matches any connective prefix.
        gen_tail = ids_row  # whole sequence; prefixes are short
        for plen in range(1, self.max_prefix_len + 1):
            if plen > len(gen_tail):
                break
            tail = tuple(gen_tail[-plen:])
            completions = self.prefix_to_completions.get(tail)
            if completions:
                idx = torch.tensor(completions, dtype=torch.long,
                                   device=scores.device)
                scores[:, idx] = scores[:, idx] - self.lam
                self.n_completions_blocked += 1
                applied = True

        if applied:
            self.n_penalized_steps += 1
        return scores
