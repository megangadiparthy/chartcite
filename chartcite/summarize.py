"""Summaries that cite their sources.

Two summarizers share one output format: sentences, each ending with the IDs
of the facts that support it, e.g. "HbA1c fell from 9.1% to 7.9% [T1]."

* ``template_summary``: deterministic, no API key. Phrasing and date formats
  vary with a seed, so the verifier is tested against more than one way of
  saying the same thing.
* ``llm_summary``: sends the fact table to an LLM with instructions to cite.
  Bring your own key (ANTHROPIC_API_KEY or GEMINI_API_KEY); see llm.py.
"""

from __future__ import annotations

import random
from datetime import date

from .facts import Fact, fact_table

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
COND_NAMES = {"cond:t2dm": "type 2 diabetes", "cond:htn": "hypertension", "cond:hld": "hyperlipidemia",
              "cond:asthma": "asthma", "cond:ckd3": "chronic kidney disease stage 3",
              "cond:depression": "depression"}
MED_NAMES = {"med:metformin": "metformin ER", "med:lisinopril": "lisinopril", "med:amlodipine": "amlodipine",
             "med:atorvastatin": "atorvastatin", "med:empagliflozin": "empagliflozin",
             "med:albuterol": "albuterol", "med:sertraline": "sertraline"}


def _date(d: date, rng: random.Random, precision: str = "day") -> str:
    if precision == "year":
        return str(d.year)
    if precision == "month":
        return rng.choice([f"{MONTHS[d.month - 1]} {d.year}", f"{MONTHS_LONG[d.month - 1]} {d.year}"])
    return rng.choice([f"{MONTHS[d.month - 1]} {d.day}, {d.year}", f"{MONTHS_LONG[d.month - 1]} {d.day}, {d.year}",
                       d.isoformat()])


def _cite(*facts: Fact) -> str:
    return "".join(f"[{f.id}]" for f in facts)


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _first(facts, kind, concept=None):
    for f in facts:
        if f.kind == kind and (concept is None or concept in f.concepts):
            return f
    return None


def _latest(facts, concept):
    obs = [f for f in facts if f.kind == "observation" and concept in f.concepts]
    return obs[-1] if obs else None


def template_summary(facts: list[Fact], seed: int = 0) -> str:
    rng = random.Random(seed)
    s: list[str] = []
    pt = _first(facts, "patient")
    conds = [f for f in facts if f.kind == "condition"]
    meds = [f for f in facts if f.kind == "medication"]
    allergies = [f for f in facts if f.kind == "allergy"]

    # 1. who
    noun = {"female": rng.choice(["woman", "female patient"]), "male": rng.choice(["man", "male patient"])}
    names = [COND_NAMES[next(c for c in f.concepts if c in COND_NAMES)] for f in conds]
    s.append(f"{pt.value['given']} {pt.value['family']} is a {pt.value['age']}-year-old "
             f"{noun.get(pt.value['sex'], 'patient')} with {_join(names)} {_cite(pt, *conds)}.")

    # 2. the longest-standing condition
    if conds:
        c = conds[0]
        verb = rng.choice(["was diagnosed in", "dates back to", "has been documented since"])
        s.append(f"{COND_NAMES[next(x for x in c.concepts if x in COND_NAMES)].capitalize()} {verb} "
                 f"{_date(c.when, rng, rng.choice(['year', 'month']))} {_cite(c)}.")

    # 3. current medications
    active = [m for m in meds if m.status == "active"]
    if active:
        items = []
        for m in active:
            name = MED_NAMES[next(c for c in m.concepts if c in MED_NAMES)]
            dose = m.value["dose"].split(" ")[0:2]
            items.append(f"{name} {' '.join(dose)}" if rng.random() < 0.7 else name)
        lead = rng.choice(["Current medications include", "Active medications are", "She is currently taking"
                           if pt.value["sex"] == "female" else "He is currently taking"])
        s.append(f"{lead} {_join(items)} {_cite(*active)}.")

    # 4. stopped medication and its replacement
    for m in meds:
        if m.status != "stopped":
            continue
        name = MED_NAMES[next(c for c in m.concepts if c in MED_NAMES)]
        stop = m.value["stop"]
        repl = next((a for a in active if a.when == stop), None)
        why = f" because of {m.value['reason']}" if m.value.get("reason") else ""
        verb = rng.choice(["was stopped", "was discontinued"])
        if repl:
            rname = MED_NAMES[next(c for c in repl.concepts if c in MED_NAMES)]
            s.append(f"{name.capitalize()} {verb} in {_date(stop, rng, 'month')}{why}, and {rname} was started "
                     f"{_cite(m, repl)}.")
        else:
            s.append(f"{name.capitalize()} {verb} in {_date(stop, rng, 'month')}{why} {_cite(m)}.")

    # 5. glycemic control
    tr = next((f for f in facts if f.kind == "trend" and "lab:a1c" in f.concepts), None)
    if tr:
        first, last = tr.value["first"], tr.value["last"]
        d0, d1 = tr.dates[0], tr.dates[-1]
        if tr.direction == "flat":
            s.append(f"HbA1c has been stable, {first:.1f}% in {_date(d0, rng, 'month')} and {last:.1f}% in "
                     f"{_date(d1, rng, 'month')} {_cite(tr)}.")
        else:
            verb = {"down": rng.choice(["fell", "improved", "came down"]),
                    "up": rng.choice(["rose", "increased", "worsened"])}[tr.direction]
            s.append(f"HbA1c {verb} from {first:.1f}% ({_date(d0, rng, 'month')}) to {last:.1f}% "
                     f"({_date(d1, rng, 'month')}) {_cite(tr)}.")

    # 6. blood pressure
    bp = _latest(facts, "vital:bp")
    if bp:
        s.append(f"{rng.choice(['Most recent', 'Latest', 'Last recorded'])} blood pressure was "
                 f"{bp.numbers[0]:.0f}/{bp.numbers[1]:.0f} mmHg on {_date(bp.when, rng)} {_cite(bp)}.")

    # 7. kidney function
    cr, egfr = _latest(facts, "lab:creatinine"), _latest(facts, "lab:egfr")
    if cr and egfr:
        s.append(f"Latest creatinine was {cr.value:.2f} mg/dL with an eGFR of {egfr.value:.0f} mL/min/1.73m2 "
                 f"({_date(cr.when, rng)}) {_cite(cr, egfr)}.")

    # 8. lipids
    ldl = next((f for f in facts if f.kind == "trend" and "lab:ldl" in f.concepts), None)
    statin = next((m for m in active if "med:atorvastatin" in m.concepts), None)
    if ldl and ldl.direction != "flat":
        verb = "fell" if ldl.direction == "down" else "rose"
        tail = " on atorvastatin" if statin else ""
        s.append(f"LDL {verb} from {ldl.value['first']:.0f} to {ldl.value['last']:.0f} mg/dL{tail} "
                 f"{_cite(ldl, *( [statin] if statin else []))}.")

    # 9. weight
    w, bmi = _latest(facts, "vital:weight"), _latest(facts, "vital:bmi")
    if w and bmi:
        s.append(f"Weight is {w.value:.1f} kg (BMI {bmi.value:.1f}) as of {_date(w.when, rng)} {_cite(w, bmi)}.")

    # 10. allergies
    if allergies:
        subs = []
        for a in allergies:
            sub = "penicillin" if "allergen:penicillin" in a.concepts else "latex"
            rx = (a.resource.get("reaction") or [{}])[0].get("manifestation", [{}])[0].get("text")
            subs.append(f"{sub} ({rx})" if rx else sub)
        s.append(f"Allergies: {_join(subs)} {_cite(*allergies)}.")
    else:
        s.append(f"No allergies are recorded {_cite(pt)}.")
    return " ".join(s)


PROMPT = """You are writing a short clinical summary for a clinician who is about to see this patient.

Use ONLY the facts below. Each fact has an ID in brackets.

Rules:
1. Write 6 to 10 sentences of plain prose, under 180 words. No headings or bullet points.
2. End EVERY sentence with the IDs of the facts that support it, like this: "... on atorvastatin [F7][T2]."
3. Every number, date, drug and diagnosis you mention must appear in the facts you cite.
4. Write dates as "Sep 2025" or "Sep 12, 2025".
5. Do not add interpretation, advice or anything not in the facts.

Facts:
{facts}

Summary:"""


def build_prompt(facts: list[Fact]) -> str:
    return PROMPT.format(facts=fact_table(facts))


def llm_summary(facts: list[Fact], provider: str, model: str, **kw) -> str:
    from .llm import complete
    return complete(build_prompt(facts), provider=provider, model=model, **kw).strip()
