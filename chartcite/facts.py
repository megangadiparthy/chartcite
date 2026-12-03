"""Turn a FHIR R4 Bundle into a numbered fact table.

Each fact is one checkable statement with an ID the summary must cite
("F12"), plus the machine-readable parts the verifier compares against:
concepts, numbers, dates, units and (for medications) status. Trend facts
("T3") are derived from two or more lab results and keep links to them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .vocab import find_terms

LAB_KEYS = {  # LOINC -> (concept, short name, unit, decimals)
    "4548-4": ("lab:a1c", "HbA1c", "%", 1),
    "2345-7": ("lab:glucose", "fasting glucose", "mg/dL", 0),
    "2160-0": ("lab:creatinine", "creatinine", "mg/dL", 2),
    "33914-3": ("lab:egfr", "eGFR", "mL/min/1.73m2", 0),
    "2093-3": ("lab:chol", "total cholesterol", "mg/dL", 0),
    "13457-7": ("lab:ldl", "LDL", "mg/dL", 0),
    "2085-9": ("lab:hdl", "HDL", "mg/dL", 0),
    "2571-8": ("lab:trig", "triglycerides", "mg/dL", 0),
    "39156-5": ("vital:bmi", "BMI", "kg/m2", 1),
    "29463-7": ("vital:weight", "weight", "kg", 1),
    "85354-9": ("vital:bp", "blood pressure", "mmHg", 0),
}
# Smallest change worth calling a rise or fall, per concept.
MIN_CHANGE = {"lab:a1c": 0.2, "lab:glucose": 8, "lab:creatinine": 0.08, "lab:egfr": 4, "lab:chol": 10,
              "lab:ldl": 8, "lab:hdl": 4, "lab:trig": 20, "vital:bmi": 0.5, "vital:weight": 1.5, "vital:bp": 5}


@dataclass
class Fact:
    id: str
    kind: str                         # patient, condition, medication, allergy, observation, visits, trend
    text: str                         # what a reader sees
    concepts: set[str] = field(default_factory=set)
    numbers: list[float] = field(default_factory=list)
    dates: list[date] = field(default_factory=list)
    units: set[str] = field(default_factory=set)
    status: str | None = None         # medications: active / stopped
    direction: str | None = None      # trends: up / down / flat
    when: date | None = None          # main date, for sorting
    pairs: list[tuple[float, date]] = field(default_factory=list)  # (value, date) results
    ratios: list[tuple[float, float]] = field(default_factory=list)  # blood pressure (systolic, diastolic)
    value: Any = None
    sources: list[str] = field(default_factory=list)   # FHIR references
    resource: Any = None              # raw FHIR (or list of refs for trends)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "text": self.text, "sources": self.sources}


def _d(s: str | None) -> date | None:
    return date.fromisoformat(s[:10]) if s else None


def _nums(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def _concepts(text: str) -> set[str]:
    out: set[str] = set()
    for *_, cs in find_terms(text):
        out.update(cs)
    return out


def _fmt(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}"


def build_facts(bundle: dict) -> list[Fact]:
    res = [e["resource"] for e in bundle.get("entry", [])]
    by_type: dict[str, list[dict]] = {}
    for r in res:
        by_type.setdefault(r["resourceType"], []).append(r)
    as_of = _d(bundle.get("timestamp")) or date.today()
    facts: list[Fact] = []

    def add(**kw) -> Fact:
        f = Fact(id=f"F{len(facts) + 1}", **kw)
        facts.append(f)
        return f

    for p in by_type.get("Patient", []):
        birth = _d(p.get("birthDate"))
        age = as_of.year - birth.year - ((as_of.month, as_of.day) < (birth.month, birth.day))
        name = p.get("name", [{}])[0]
        full = " ".join(name.get("given", []) + [name.get("family", "")]).strip()
        sex = p.get("gender", "unknown")
        add(kind="patient", text=f"Patient {full}, {sex}, born {birth.isoformat()} (age {age} on {as_of.isoformat()})",
            concepts={f"sex:{sex}"}, numbers=[float(age)], dates=[birth], when=birth,
            value={"name": full, "given": name.get("given", [""])[0], "family": name.get("family", ""),
                   "sex": sex, "age": age},
            sources=[f"Patient/{p['id']}"], resource=p)

    for c in sorted(by_type.get("Condition", []), key=lambda r: r.get("onsetDateTime", "")):
        display = c["code"].get("text", "")
        onset = _d(c.get("onsetDateTime"))
        status = c.get("clinicalStatus", {}).get("coding", [{}])[0].get("code", "")
        code = c["code"].get("coding", [{}])[0].get("code", "")
        add(kind="condition", text=f"Condition: {display} (SNOMED {code}), {status}, onset {onset.isoformat()}",
            concepts=_concepts(display), dates=[onset], when=onset, status=status,
            numbers=_nums(display), value=display, sources=[f"Condition/{c['id']}"], resource=c)

    for a in by_type.get("AllergyIntolerance", []):
        display = a["code"].get("text", "")
        reaction = "; ".join(m.get("text", "") for rx in a.get("reaction", []) for m in rx.get("manifestation", []))
        rec = _d(a.get("recordedDate"))
        add(kind="allergy", text=f"Allergy: {display}" + (f", reaction: {reaction}" if reaction else "")
            + (f", recorded {rec.isoformat()}" if rec else ""),
            concepts=_concepts(display), dates=[rec] if rec else [], when=rec, value=display,
            sources=[f"AllergyIntolerance/{a['id']}"], resource=a)

    for m in sorted(by_type.get("MedicationRequest", []), key=lambda r: r.get("authoredOn", "")):
        display = m["medicationCodeableConcept"].get("text", "")
        coding = m["medicationCodeableConcept"].get("coding", [])
        code = f" (RxNorm {coding[0]['code']})" if coding else ""
        dose = "; ".join(d.get("text", "") for d in m.get("dosageInstruction", []))
        start = _d(m.get("authoredOn"))
        stop = None
        for ext in m.get("extension", []):
            if ext.get("url", "").endswith("stopped-on"):
                stop = _d(ext.get("valueDate"))
        reason = (m.get("statusReason") or {}).get("text")
        status = m.get("status")
        text = f"Medication: {display}{code}, {dose}, {status}, started {start.isoformat()}"
        if stop:
            text += f", stopped {stop.isoformat()}" + (f" ({reason})" if reason else "")
        add(kind="medication", text=text, concepts=_concepts(display), numbers=_nums(display) + _nums(dose),
            dates=[d for d in (start, stop) if d], units={"mg", "mcg"}, status=status, when=start,
            value={"display": display, "dose": dose, "reason": reason, "stop": stop},
            sources=[f"MedicationRequest/{m['id']}"], resource=m)

    encs = sorted(by_type.get("Encounter", []), key=lambda r: r["period"]["start"])
    if encs:
        vdates = [_d(e["period"]["start"]) for e in encs]
        add(kind="visits", text=f"{len(encs)} office visits from {vdates[0].isoformat()} to {vdates[-1].isoformat()}",
            numbers=[float(len(encs))], dates=vdates, when=vdates[-1], value=len(encs),
            sources=[f"Encounter/{e['id']}" for e in encs], resource=[e["id"] for e in encs])

    series: dict[str, list[Fact]] = {}
    for o in sorted(by_type.get("Observation", []), key=lambda r: r.get("effectiveDateTime", "")):
        code = o["code"].get("coding", [{}])[0].get("code")
        if code not in LAB_KEYS:
            continue
        concept, short, unit, dec = LAB_KEYS[code]
        when = _d(o.get("effectiveDateTime"))
        if code == "85354-9":
            comps = {c["code"]["coding"][0]["code"]: c["valueQuantity"]["value"] for c in o.get("component", [])}
            sbp, dbp = comps.get("8480-6"), comps.get("8462-4")
            f = add(kind="observation", text=f"Blood pressure {sbp}/{dbp} mmHg on {when.isoformat()}",
                    concepts={concept}, numbers=[float(sbp), float(dbp)], dates=[when], units={"mmHg"},
                    when=when, value=float(sbp), pairs=[(float(sbp), when), (float(dbp), when)],
                    ratios=[(float(sbp), float(dbp))],
                    sources=[f"Observation/{o['id']}"], resource=o)
        else:
            v = float(o["valueQuantity"]["value"])
            f = add(kind="observation", text=f"{short} {_fmt(v, dec)} {unit} on {when.isoformat()}",
                    concepts={concept}, numbers=[v], dates=[when], units={unit}, when=when, value=v,
                    pairs=[(v, when)], sources=[f"Observation/{o['id']}"], resource=o)
        series.setdefault(concept, []).append(f)

    # Derived trend facts: first vs last result, with every value in between.
    t = 0
    for concept, obs in series.items():
        if len(obs) < 2:
            continue
        t += 1
        code = next(k for k, v in LAB_KEYS.items() if v[0] == concept)
        _, short, unit, dec = LAB_KEYS[code]
        first, last = obs[0], obs[-1]
        change = last.value - first.value
        direction = "flat" if abs(change) < MIN_CHANGE[concept] else ("up" if change > 0 else "down")
        pct = 100.0 * change / first.value if first.value else 0.0
        if concept == "vital:bp":
            fv = f"{first.numbers[0]:.0f}/{first.numbers[1]:.0f}"
            lv = f"{last.numbers[0]:.0f}/{last.numbers[1]:.0f}"
        else:
            fv, lv = _fmt(first.value, dec), _fmt(last.value, dec)
        values = [n for o in obs for n in o.numbers]
        text = (f"{short} trend: {fv} on {first.when.isoformat()} to {lv} on {last.when.isoformat()} "
                f"({direction}, {len(obs)} results)")
        f = Fact(id=f"T{t}", kind="trend", text=text, concepts={concept},
                 numbers=values + [round(abs(change), dec), round(abs(pct))],
                 dates=[o.when for o in obs], units={unit if concept != "vital:bp" else "mmHg", "%"},
                 direction=direction, when=last.when, value={"first": first.value, "last": last.value},
                 pairs=[pr for o in obs for pr in o.pairs], ratios=[r for o in obs for r in o.ratios],
                 sources=[s for o in obs for s in o.sources], resource=[o.id for o in obs])
        facts.append(f)
    return facts


def fact_table(facts: list[Fact]) -> str:
    """Plain-text table for prompts: one '[ID] text' line per fact."""
    return "\n".join(f"[{f.id}] {f.text}" for f in facts)
