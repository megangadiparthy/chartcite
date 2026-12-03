"""How well does the verifier catch planted errors, and how often does it cry wolf?

For each synthetic patient and each phrasing variant of a correct summary:
  * false flags: correct sentences the verifier flags anyway;
  * for each error type: plant one error and check whether the broken sentence
    is flagged (for omissions: whether coverage reports something missing), and
    whether any *other* sentence got flagged by mistake.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .facts import build_facts
from .inject import BLIND_SPOTS, INJECTORS, inject
from .summarize import template_summary
from .synth import make_patient
from .verify import verify


def run(patients: int = 100, variants: int = 3, first_seed: int = 1000) -> tuple[pd.DataFrame, dict]:
    stats = defaultdict(lambda: {"trials": 0, "caught": 0, "collateral": 0})
    clean = {"summaries": 0, "sentences": 0, "false_flags": 0, "false_missing": 0}
    examples: dict[str, list] = defaultdict(list)
    for p in range(patients):
        facts = build_facts(make_patient(first_seed + p))
        for v in range(variants):
            summary = template_summary(facts, seed=v)
            rep = verify(summary, facts)
            clean["summaries"] += 1
            clean["sentences"] += len(rep.sentences)
            clean["false_flags"] += len(rep.flagged)
            clean["false_missing"] += int(bool(rep.missing))
            for kind in [*INJECTORS, *BLIND_SPOTS]:
                out = inject(summary, facts, kind, seed=p * 101 + v)
                if out is None:
                    continue
                mutated, i = out
                r2 = verify(mutated, facts)
                st = stats[kind]
                st["trials"] += 1
                if i == -1:
                    caught = bool(r2.missing)
                    others = len(r2.flagged)
                else:
                    caught = not r2.sentences[i].ok
                    others = sum(1 for j, s in enumerate(r2.sentences) if j != i and not s.ok)
                st["caught"] += int(caught)
                st["collateral"] += int(others > 0)
                if len(examples[kind]) < 2 and i >= 0:
                    examples[kind].append({"sentence": r2.sentences[i].text, "caught": caught,
                                           "issues": [x.detail for x in r2.sentences[i].issues]})
    rows = []
    for kind, st in stats.items():
        rows.append({"error": kind, "designed_for": kind in INJECTORS, "trials": st["trials"],
                     "caught": round(st["caught"] / st["trials"], 3) if st["trials"] else None,
                     "other_sentences_flagged": round(st["collateral"] / st["trials"], 3) if st["trials"] else None})
    clean["false_flag_rate"] = round(clean["false_flags"] / max(1, clean["sentences"]), 4)
    return pd.DataFrame(rows), {"clean": clean, "examples": dict(examples)}


def run_freeform(summaries: dict[str, str], seeds: int = 10) -> pd.DataFrame:
    """Plant errors in hand-written free-form summaries (keys are patient seeds)."""
    stats = defaultdict(lambda: [0, 0])
    for pseed, text in summaries.items():
        facts = build_facts(make_patient(int(pseed)))
        for kind in [*INJECTORS, *BLIND_SPOTS]:
            for s in range(seeds):
                out = inject(text, facts, kind, seed=s)
                if out is None:
                    continue
                mutated, i = out
                r = verify(mutated, facts)
                caught = bool(r.missing) if i == -1 else not r.sentences[i].ok
                stats[kind][0] += 1
                stats[kind][1] += int(caught)
    return pd.DataFrame([{"error": k, "designed_for": k in INJECTORS, "trials": n, "caught": round(c / n, 3)}
                         for k, (n, c) in stats.items()])
