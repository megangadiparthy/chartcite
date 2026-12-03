"""Measure the LLM grader against labelled data, next to the rule verifier.

Labels come from two places:

1. **Labelled by construction.** Correct template summaries for patients the
   rules were never tuned on (seeds 5000+), plus one planted error per copy
   (inject.py). We know exactly which sentence is wrong, including the two error
   types the rules cannot see (unsupported judgement, wrong reason).
2. **Labelled by a person.** Summaries written by an LLM, checked by both
   graders, and exported for a clinician to label sentence by sentence
   (`review_set`). `agreement()` scores each checker against those labels.

Everything is scored per sentence, so "caught" means the broken sentence itself
was flagged, and every other flag counts as a false alarm.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache

from .facts import Fact, build_facts
from .grader import Cache, Complete, GraderReport, grade
from .inject import BLIND_SPOTS, INJECTORS, inject
from .summarize import build_prompt as summary_prompt, template_summary
from .synth import make_patient
from .verify import Report, must_mention, split_sentences, verify
from .vocab import find_terms

FIRST_SEED = 5000          # held out: the rule verifier was developed on seeds 1000-1099
REVIEW_SEED = 6000


@lru_cache(maxsize=None)
def patient_facts(seed: int) -> list[Fact]:
    return build_facts(make_patient(seed))


@dataclass
class Trial:
    id: str
    patient: int
    kind: str                         # "clean" or an error type
    summary: str
    broken: int | None = None         # index of the broken sentence; -1 = omission; None = clean
    expected_missing: list[str] = field(default_factory=list)


@dataclass
class Result:
    trial: Trial
    rules: Report
    llm: GraderReport


def _concepts(sentences: list[str]) -> set[str]:
    return {c for s in sentences for *_, cs in find_terms(s) for c in cs}


def build_trials(patients: int = 25, first_seed: int = FIRST_SEED) -> list[Trial]:
    trials = []
    for p in range(patients):
        seed = first_seed + p
        facts = patient_facts(seed)
        v = p % 3
        clean = template_summary(facts, seed=v)
        trials.append(Trial(f"{seed}-clean", seed, "clean", clean))
        for kind in [*INJECTORS, *BLIND_SPOTS]:
            out = inject(clean, facts, kind, seed=p * 101 + v)
            if out is None:
                continue
            mutated, i = out
            expected = []
            if i == -1:
                before, after = split_sentences(clean), split_sentences(mutated)
                gone = _concepts([s for s in before if s not in after]) - _concepts(after)
                expected = [f.id for f in must_mention(facts) if f.concepts & gone]
            trials.append(Trial(f"{seed}-{kind}", seed, kind, mutated, i, expected))
    return trials


def run_trials(trials: list[Trial], complete: Complete, model: str, cache: Cache | None = None,
               workers: int = 6, progress=None) -> list[Result]:
    def one(t: Trial) -> Result:
        facts = patient_facts(t.patient)
        return Result(t, verify(t.summary, facts), grade(t.summary, facts, complete, model, cache))

    results: list[Result | None] = [None] * len(trials)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, t): k for k, t in enumerate(trials)}
        for done, fut in enumerate(as_completed(futures), start=1):
            results[futures[fut]] = fut.result()
            if progress and (done % 25 == 0 or done == len(trials)):
                progress(f"  graded {done}/{len(trials)}")
    return results  # type: ignore[return-value]


# --- statistics -----------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return math.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def _prf(truth: list[bool], pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(truth, pred))
    fp = sum(p and not t for t, p in zip(truth, pred))
    fn = sum(t and not p for t, p in zip(truth, pred))
    tn = sum(not t and not p for t, p in zip(truth, pred))
    prec = tp / (tp + fp) if tp + fp else math.nan
    rec = tp / (tp + fn) if tp + fn else math.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 3), "recall": round(rec, 3),
            "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else math.nan}


def _caught(r: Result) -> tuple[bool, bool]:
    t = r.trial
    if t.broken == -1:
        return bool(r.rules.missing), bool(set(r.llm.not_mentioned) & set(t.expected_missing))
    i = t.broken
    return (not r.rules.sentences[i].ok), (r.llm.sentences[i].supported is False)


def score(results: list[Result], examples: int = 6) -> dict:
    per_kind: dict[str, Counter] = defaultdict(Counter)
    truth, rules_flags, llm_flags = [], [], []
    misses, false_flags = defaultdict(list), []
    clean = Counter()
    for r in results:
        t = r.trial
        n = len(r.rules.sentences)
        bad = [j == t.broken for j in range(n)]
        rf = [not s.ok for s in r.rules.sentences]
        lf = [v.supported is False for v in r.llm.sentences]
        truth += bad
        rules_flags += rf
        llm_flags += lf
        clean["unanswered"] += sum(v.supported is None for v in r.llm.sentences)
        clean["parse_errors"] += int(r.llm.error is not None)
        for j in range(n):
            if lf[j] and not bad[j] and len(false_flags) < 40:
                v = r.llm.sentences[j]
                false_flags.append({"trial": t.id, "sentence": v.text, "category": v.category, "reason": v.reason})
        if t.kind == "clean":
            clean["summaries"] += 1
            clean["sentences"] += n
            clean["rules_false_flags"] += sum(rf)
            clean["llm_false_flags"] += sum(lf)
            clean["llm_false_not_mentioned"] += int(bool(r.llm.not_mentioned))
            continue
        rc, lc = _caught(r)
        st = per_kind[t.kind]
        st["trials"] += 1
        st["rules"] += rc
        st["llm"] += lc
        st["either"] += rc or lc
        st["llm_other_flags"] += int(any(f for j, f in enumerate(lf) if j != t.broken))
        if not lc and len(misses[t.kind]) < examples:
            v = r.llm.sentences[t.broken] if t.broken is not None and t.broken >= 0 else None
            misses[t.kind].append({"trial": t.id, "sentence": v.text if v else "(omission)",
                                   "llm_said": (v.category, v.reason) if v else r.llm.not_mentioned})

    table = []
    for kind in [*INJECTORS, *BLIND_SPOTS]:
        st = per_kind.get(kind)
        if not st:
            continue
        n = st["trials"]
        table.append({"error": kind, "rules_designed_for": kind in INJECTORS, "trials": n,
                      "rules": round(st["rules"] / n, 3), "llm": round(st["llm"] / n, 3),
                      "llm_ci": wilson(st["llm"], n), "either": round(st["either"] / n, 3),
                      "llm_other_sentences_flagged": round(st["llm_other_flags"] / n, 3)})
    either = [a or b for a, b in zip(rules_flags, llm_flags)]
    return {
        "table": table,
        "clean": dict(clean),
        "sentence_level": {"rules": _prf(truth, rules_flags), "llm": _prf(truth, llm_flags),
                           "either": _prf(truth, either),
                           "kappa_rules_vs_llm": cohen_kappa(rules_flags, llm_flags)},
        "llm_misses": dict(misses),
        "llm_false_flags": false_flags,
    }


# --- LLM-written summaries, for a person to label ---------------------------------

def review_set(n: int, writer: Complete, writer_model: str, grader: Complete, grader_model: str,
               cache: Cache | None = None, first_seed: int = REVIEW_SEED) -> list[dict]:
    """Summaries written by an LLM, checked by both graders, ready for a clinician to label blind."""
    out = []
    for k in range(n):
        seed = first_seed + k
        facts = patient_facts(seed)
        prompt = summary_prompt(facts)
        text = cache.get(writer_model, prompt) if cache is not None else None
        if text is None:
            text = writer(prompt).strip()
            if cache is not None:
                cache.put(writer_model, prompt, text)
        rules = verify(text, facts)
        llm = grade(text, facts, grader, grader_model, cache)
        out.append({
            "patient_seed": seed,
            "writer_model": writer_model,
            "facts": [{"id": f.id, "text": f.text} for f in facts],
            "sentences": [{"n": i + 1, "text": s.text, "rules_ok": s.ok,
                           "rules_issues": [x.detail for x in s.issues],
                           "llm_supported": v.supported, "llm_category": v.category, "llm_reason": v.reason}
                          for i, (s, v) in enumerate(zip(rules.sentences, llm.sentences))],
            "rules_missing": [f.id for f in rules.missing],
            "llm_not_mentioned": llm.not_mentioned,
        })
    return out


def agreement(review: list[dict], labels: list[dict]) -> dict:
    """Score each checker against a person's labels.

    labels: [{"patient_seed": 6000, "n": 3, "label": "wrong" | "right" | "unsure", ...}]
    "unsure" labels are left out. Returns precision/recall of each checker for
    finding the sentences the person marked wrong, and Cohen's kappa.
    """
    lab = {(int(x["patient_seed"]), int(x["n"])): x["label"] for x in labels if x.get("label") in ("right", "wrong")}
    truth, rf, lf = [], [], []
    for item in review:
        for s in item["sentences"]:
            key = (item["patient_seed"], s["n"])
            if key not in lab:
                continue
            truth.append(lab[key] == "wrong")
            rf.append(not s["rules_ok"])
            lf.append(s["llm_supported"] is False)
    either = [a or b for a, b in zip(rf, lf)]
    return {"labelled_sentences": len(truth), "marked_wrong": sum(truth),
            "rules": _prf(truth, rf), "llm": _prf(truth, lf), "either": _prf(truth, either),
            "kappa_person_vs_rules": cohen_kappa(truth, rf), "kappa_person_vs_llm": cohen_kappa(truth, lf)}
