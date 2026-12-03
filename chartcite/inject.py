"""Plant known errors in a correct summary, to measure what the verifier catches.

Each injector edits ONE sentence (or adds one) and returns the new summary and
the index of the sentence it broke, or None if the summary has nothing it can
break. Three error types are included that the verifier is NOT designed to
catch, so the evaluation shows its blind spots instead of only its strengths.
"""

from __future__ import annotations

import random
import re
from datetime import date

from .facts import Fact
from .summarize import MONTHS, MONTHS_LONG
from .verify import CITE, find_dates, find_numbers, split_sentences
from .vocab import find_terms

DISTRACTOR_MEDS = ["losartan", "simvastatin", "glipizide", "hydrochlorothiazide", "metoprolol", "insulin glargine"]
DISTRACTOR_CONDS = ["atrial fibrillation", "heart failure", "COPD", "coronary artery disease", "hypothyroidism"]
FLIPS = [("improved", "worsened"), ("fell", "rose"), ("came down", "went up"), ("worsened", "improved"),
         ("rose", "fell"), ("increased", "decreased"), ("has been stable", "has risen")]
UNIT_SWAPS = [("mg/dL", "mmol/L"), ("mmHg", "kg"), (" kg ", " lb "), ("%", " mmol/mol")]


def _join(sentences: list[str]) -> str:
    return " ".join(sentences)


def _pick(rng: random.Random, sentences: list[str], ok) -> int | None:
    idx = [i for i, s in enumerate(sentences) if ok(s)]
    return rng.choice(idx) if idx else None


def _shift_month(d: date, k: int) -> date:
    m = d.month - 1 + k
    y = d.year + m // 12
    return date(y, m % 12 + 1, min(d.day, 28))


def _render(d: date, style: str, surface: str) -> str:
    long = any(m in surface for m in MONTHS_LONG)
    mon = MONTHS_LONG[d.month - 1] if long else MONTHS[d.month - 1]
    return {"iso": d.isoformat(), "mdy": f"{mon} {d.day}, {d.year}", "dmy": f"{d.day} {mon} {d.year}",
            "my": f"{mon} {d.year}", "m/y": f"{d.month}/{d.year}", "y": str(d.year)}[style]


def number_change(sents, facts, rng):
    i = _pick(rng, sents, lambda s: find_numbers(s))
    if i is None:
        return None
    s, e, x, dec = rng.choice(find_numbers(sents[i]))
    if dec:
        new = x + rng.choice([-1, 1]) * rng.uniform(0.3, 1.2)
    else:
        new = round(x * (1 + rng.choice([-1, 1]) * rng.uniform(0.12, 0.3)))
        if new == x:
            new = x + 3
    new_s = f"{max(new, 0.1):.{dec}f}"
    sents[i] = sents[i][:s] + new_s + sents[i][e:]
    return sents, i


def date_shift(sents, facts, rng):
    i = _pick(rng, sents, lambda s: find_dates(CITE.sub(lambda m: " " * len(m.group(0)), s)))
    if i is None:
        return None
    s, e, d, precision, style = rng.choice(find_dates(CITE.sub(lambda m: " " * len(m.group(0)), sents[i])))
    k = rng.choice([-14, -7, -4, 4, 7, 14]) if precision != "year" else rng.choice([-12, 12, 24])
    sents[i] = sents[i][:s] + _render(_shift_month(d, k), style, sents[i][s:e]) + sents[i][e:]
    return sents, i


def _swap_term(sents, rng, prefix, pool):
    i = _pick(rng, sents, lambda s: any(c.startswith(prefix) for *_, cs in find_terms(s) for c in cs))
    if i is None:
        return None
    hits = [(s, e) for s, e, _, cs in find_terms(sents[i]) if any(c.startswith(prefix) for c in cs)]
    s, e = rng.choice(hits)
    present = sents[i].lower()
    choice = rng.choice([p for p in pool if p.lower() not in present])
    sents[i] = sents[i][:s] + (choice.capitalize() if s == 0 else choice) + sents[i][e:]
    return sents, i


def drug_swap(sents, facts, rng):
    return _swap_term(sents, rng, "med:", DISTRACTOR_MEDS)


def condition_swap(sents, facts, rng):
    return _swap_term(sents, rng, "cond:", DISTRACTOR_CONDS)


def direction_flip(sents, facts, rng):
    i = _pick(rng, sents, lambda s: any(a in s for a, _ in FLIPS))
    if i is None:
        return None
    a, b = next((a, b) for a, b in FLIPS if a in sents[i])
    sents[i] = sents[i].replace(a, b, 1)
    return sents, i


def status_flip(sents, facts, rng):
    def ok(s):
        return re.search(r"was (stopped|discontinued)", s) or re.match(
            r"(Current medications include|Active medications are|She is currently taking|He is currently taking)", s)
    i = _pick(rng, sents, ok)
    if i is None:
        return None
    s = sents[i]
    if re.search(r"was (stopped|discontinued)", s):
        s = re.sub(r"was (stopped|discontinued)", "was started", s, count=1)
    else:
        s = re.sub(r"^(Current medications include|Active medications are|She is currently taking|He is currently taking)",
                   "Medications that were stopped include", s)
    sents[i] = s
    return sents, i


def unit_change(sents, facts, rng):
    i = _pick(rng, sents, lambda s: any(a in s for a, _ in UNIT_SWAPS))
    if i is None:
        return None
    a, b = next((a, b) for a, b in UNIT_SWAPS if a in sents[i])
    sents[i] = sents[i].replace(a, b, 1)
    return sents, i


def drop_citation(sents, facts, rng):
    i = rng.randrange(len(sents))
    sents[i] = re.sub(r"\s*(\[[FT]\d+\])+", "", sents[i])
    return sents, i


def wrong_citation(sents, facts, rng):
    i = _pick(rng, sents, lambda s: CITE.search(s))
    if i is None:
        return None
    cited = set(CITE.findall(sents[i]))
    kinds = {f.kind for f in facts if f.id in cited}
    pool = [f.id for f in facts if f.kind not in kinds and f.kind in ("observation", "condition", "allergy")]
    if not pool:
        return None
    new = rng.choice(pool)
    sents[i] = re.sub(r"(\[[FT]\d+\])+", f"[{new}]", sents[i])
    return sents, i


def fabricated_sentence(sents, facts, rng):
    cond = rng.choice([f for f in facts if f.kind == "condition"] or facts)
    pt = next(f for f in facts if f.kind == "patient")
    pron = "She" if pt.value["sex"] == "female" else "He"
    new = f"{pron} also has a history of {rng.choice(DISTRACTOR_CONDS)} [{cond.id}]."
    i = rng.randrange(1, len(sents) + 1)
    sents.insert(i, new)
    return sents, i


def value_swap(sents, facts, rng):
    """Swap two numbers inside one sentence (e.g. creatinine and eGFR values)."""
    i = _pick(rng, sents, lambda s: len({x for *_, x, _ in find_numbers(s)}) >= 2 and "year-old" not in s)
    if i is None:
        return None
    nums = find_numbers(sents[i])
    a, b = nums[0], next(n for n in nums[1:] if n[2] != nums[0][2])
    s = sents[i]
    sa, sb = s[a[0]:a[1]], s[b[0]:b[1]]
    sents[i] = s[:a[0]] + sb + s[a[1]:b[0]] + sa + s[b[1]:]
    return sents, i


def name_swap(sents, facts, rng):
    """Wrong patient name in the opening sentence."""
    pt = next(f for f in facts if f.kind == "patient")
    if not sents[0].startswith(pt.value["given"]):
        return None
    sents[0] = sents[0].replace(pt.value["given"], rng.choice(["Dana", "Marcus", "Elena"]), 1)
    return sents, 0


def omission(sents, facts, rng):
    """Drop the allergy or medication sentence. Caught by the coverage report, not a sentence check."""
    def sole_mention(i):
        if not sents[i].startswith(("Allergies:", "Current medications", "Active medications",
                                    "She is currently", "He is currently")):
            return False
        here = {c for *_, cs in find_terms(sents[i]) for c in cs if c.startswith(("med:", "allergen:"))}
        elsewhere = {c for j, s in enumerate(sents) if j != i for *_, cs in find_terms(s) for c in cs}
        return bool(here - elsewhere)   # something would vanish from the summary entirely
    idx = [i for i in range(len(sents)) if sole_mention(i)]
    if not idx:
        return None
    del sents[rng.choice(idx)]
    return sents, -1


def date_swap(sents, facts, rng):
    """Swap two different dates inside one sentence."""
    def dates_of(s):
        return find_dates(CITE.sub(lambda m: " " * len(m.group(0)), s))
    i = _pick(rng, sents, lambda s: len({d for _, _, d, _, _ in dates_of(s)}) >= 2)
    if i is None:
        return None
    ds = dates_of(sents[i])
    a, b = ds[0], next(x for x in ds[1:] if x[2] != ds[0][2])
    s = sents[i]
    sa, sb = s[a[0]:a[1]], s[b[0]:b[1]]
    sents[i] = s[:a[0]] + sb + s[a[1]:b[0]] + sa + s[b[1]:]
    return sents, i


# --- errors the verifier is not built to catch (reported as blind spots) ------

def interpretation(sents, facts, rng):
    """An unsupported clinical judgement with no checkable number, date or term."""
    tr = next((f for f in facts if f.kind == "trend"), None)
    cite = tr.id if tr else facts[0].id
    new = rng.choice(["Overall control is excellent", "The current regimen is clearly working",
                      "No changes to therapy are needed"]) + f" [{cite}]."
    i = rng.randrange(1, len(sents) + 1)
    sents.insert(i, new)
    return sents, i


def reason_change(sents, facts, rng):
    """Wrong reason for stopping a drug: reasons are free text and not checked."""
    i = _pick(rng, sents, lambda s: "because of" in s)
    if i is None:
        return None
    sents[i] = re.sub(r"because of [a-z ]+?(,|\s\[)", lambda m: "because of dizziness" + m.group(1), sents[i], count=1)
    return sents, i


INJECTORS = {
    "Changed number": number_change,
    "Shifted date": date_shift,
    "Swapped drug": drug_swap,
    "Swapped diagnosis": condition_swap,
    "Flipped trend": direction_flip,
    "Flipped medication status": status_flip,
    "Changed unit": unit_change,
    "Values swapped within a sentence": value_swap,
    "Dates swapped within a sentence": date_swap,
    "Citation removed": drop_citation,
    "Wrong fact cited": wrong_citation,
    "Invented diagnosis sentence": fabricated_sentence,
    "Wrong patient name": name_swap,
    "Dropped allergy/medication sentence": omission,
}
BLIND_SPOTS = {
    "Unsupported judgement": interpretation,
    "Wrong reason for stopping a drug": reason_change,
}


def inject(summary: str, facts: list[Fact], kind: str, seed: int = 0):
    fn = {**INJECTORS, **BLIND_SPOTS}[kind]
    out = fn(split_sentences(summary), facts, random.Random(seed))
    if out is None:
        return None
    sents, i = out
    return _join(sents), i
