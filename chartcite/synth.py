"""Synthetic patients as FHIR R4 Bundles.

Every patient here is invented. The generator builds a small but clinically
coherent chart: chronic conditions with onset dates, the medications that go
with them (including one that was stopped and replaced), labs that move the way
they would on treatment, vitals at each visit, and allergies.

Codes: SNOMED CT for conditions and allergies, LOINC for labs and vitals,
RxNorm for the four medications whose codes are listed below. Other
medications carry text only, which real records do too.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

SNOMED = "http://snomed.info/sct"
LOINC = "http://loinc.org"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
UCUM = "http://unitsofmeasure.org"

CONDITIONS = {
    "t2dm": ("44054006", "Type 2 diabetes mellitus"),
    "htn": ("59621000", "Essential hypertension"),
    "hld": ("55822004", "Hyperlipidemia"),
    "asthma": ("195967001", "Asthma"),
    "ckd3": ("433144002", "Chronic kidney disease stage 3"),
    "depression": ("35489007", "Depressive disorder"),
}

# key: (RxNorm code or None, display, short name, dose text)
MEDICATIONS = {
    "metformin": ("860975", "24 HR metformin hydrochloride 500 MG Extended Release Oral Tablet",
                  "metformin ER", "500 mg once daily"),
    "lisinopril": ("314076", "lisinopril 10 MG Oral Tablet", "lisinopril", "10 mg once daily"),
    "amlodipine": ("197361", "amlodipine 5 MG Oral Tablet", "amlodipine", "5 mg once daily"),
    "atorvastatin": ("259255", "atorvastatin 80 MG Oral Tablet", "atorvastatin", "80 mg once daily"),
    "empagliflozin": (None, "empagliflozin 10 mg oral tablet", "empagliflozin", "10 mg once daily"),
    "albuterol": (None, "albuterol 90 mcg/actuation inhaler", "albuterol", "2 puffs as needed"),
    "sertraline": (None, "sertraline 50 mg oral tablet", "sertraline", "50 mg once daily"),
}

ALLERGIES = {
    "penicillin": ("91936005", "Allergy to penicillin", "penicillin", "hives"),
    "latex": ("300916003", "Latex allergy", "latex", "contact dermatitis"),
}

# key: (LOINC, display, unit, short name)
LABS = {
    "a1c": ("4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "%", "HbA1c"),
    "glucose": ("2345-7", "Glucose [Mass/volume] in Serum or Plasma", "mg/dL", "fasting glucose"),
    "creatinine": ("2160-0", "Creatinine [Mass/volume] in Serum or Plasma", "mg/dL", "creatinine"),
    "egfr": ("33914-3", "Glomerular filtration rate/1.73 sq M.predicted", "mL/min/1.73m2", "eGFR"),
    "chol": ("2093-3", "Cholesterol [Mass/volume] in Serum or Plasma", "mg/dL", "total cholesterol"),
    "ldl": ("13457-7", "Cholesterol in LDL [Mass/volume] in Serum or Plasma by calculation", "mg/dL", "LDL"),
    "hdl": ("2085-9", "Cholesterol in HDL [Mass/volume] in Serum or Plasma", "mg/dL", "HDL"),
    "trig": ("2571-8", "Triglyceride [Mass/volume] in Serum or Plasma", "mg/dL", "triglycerides"),
}
VITALS = {
    "bp": ("85354-9", "Blood pressure panel with all children optional", "mm[Hg]", "blood pressure"),
    "sbp": ("8480-6", "Systolic blood pressure", "mm[Hg]", "systolic"),
    "dbp": ("8462-4", "Diastolic blood pressure", "mm[Hg]", "diastolic"),
    "bmi": ("39156-5", "Body mass index (BMI) [Ratio]", "kg/m2", "BMI"),
    "weight": ("29463-7", "Body weight", "kg", "weight"),
}

FIRST = {"female": ["Maya", "Rosa", "Lena", "Priya", "Grace", "Nora", "Ivy", "Alma", "Tess", "June"],
         "male": ["Omar", "Theo", "Ravi", "Felix", "Hugo", "Silas", "Arlo", "Jonah", "Emil", "Kenji"]}
LAST = ["Okafor", "Lindqvist", "Marchetti", "Halvorsen", "Ibarra", "Castellanos", "Nakamura",
        "Brennan", "Delacroix", "Varga", "Oyelaran", "Szabo", "Quintero", "Abernathy"]


@dataclass
class _Ctx:
    rng: np.random.Generator
    patient_id: str
    entries: list
    n: int = 0

    def new_id(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}-{self.n}"

    def add(self, resource: dict) -> dict:
        self.entries.append({"fullUrl": f"urn:uuid:{uuid.UUID(int=int(self.rng.integers(0, 2**63)) << 64 | self.n)}",
                             "resource": resource})
        return resource


def _coding(system: str, code: str | None, display: str) -> dict:
    if code is None:
        return {"text": display}
    return {"coding": [{"system": system, "code": code, "display": display}], "text": display}


def _obs(ctx: _Ctx, key: str, value: float, when: date, enc: str, decimals: int, table=LABS) -> dict:
    code, display, unit, _ = table[key]
    category = "laboratory" if table is LABS else "vital-signs"
    return ctx.add({
        "resourceType": "Observation", "id": ctx.new_id("obs"), "status": "final",
        "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                  "code": category}]}],
        "code": _coding(LOINC, code, display),
        "subject": {"reference": f"Patient/{ctx.patient_id}"},
        "encounter": {"reference": f"Encounter/{enc}"},
        "effectiveDateTime": when.isoformat(),
        "valueQuantity": {"value": round(float(value), decimals), "unit": unit, "system": UCUM, "code": unit},
    })


def make_patient(seed: int, as_of: date = date(2026, 10, 1)) -> dict:
    """Return one synthetic patient as a FHIR R4 Bundle (dict)."""
    rng = np.random.default_rng(seed)
    pid = f"pt-{seed:04d}"
    ctx = _Ctx(rng=rng, patient_id=pid, entries=[])
    sex = "female" if rng.random() < 0.5 else "male"
    age = int(rng.integers(42, 79))
    birth = as_of - timedelta(days=int(age * 365.25 + rng.integers(0, 330)))
    name = {"family": str(rng.choice(LAST)), "given": [str(rng.choice(FIRST[sex]))]}
    ctx.add({"resourceType": "Patient", "id": pid, "gender": sex, "birthDate": birth.isoformat(),
             "name": [name]})

    # Conditions: everyone gets hypertension or diabetes; others are added at random.
    conds = {"htn"} if rng.random() < 0.5 else {"t2dm"}
    for key, p in [("t2dm", 0.5), ("htn", 0.55), ("hld", 0.6), ("asthma", 0.2), ("depression", 0.25)]:
        if rng.random() < p:
            conds.add(key)
    if "t2dm" in conds and rng.random() < 0.35:
        conds.add("ckd3")

    first_visit = as_of - timedelta(days=int(rng.integers(700, 1000)))
    onset = {c: first_visit - timedelta(days=int(rng.integers(30, 2500))) for c in sorted(conds)}
    for a in ALLERGIES:
        if rng.random() < 0.25:
            code, display, substance, reaction = ALLERGIES[a]
            ctx.add({"resourceType": "AllergyIntolerance", "id": ctx.new_id("alg"),
                     "clinicalStatus": _coding("http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "active", "Active"),
                     "code": _coding(SNOMED, code, display), "patient": {"reference": f"Patient/{pid}"},
                     "recordedDate": (first_visit - timedelta(days=int(rng.integers(100, 3000)))).isoformat(),
                     "reaction": [{"manifestation": [{"text": reaction}]}]})

    # Visits roughly every 3-5 months.
    visits = [first_visit]
    while True:
        nxt = visits[-1] + timedelta(days=int(rng.integers(90, 150)))
        if nxt > as_of - timedelta(days=10):
            break
        visits.append(nxt)
    encs = []
    for v in visits:
        e = ctx.add({"resourceType": "Encounter", "id": ctx.new_id("enc"), "status": "finished",
                     "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "AMB",
                               "display": "ambulatory"},
                     "type": [{"text": "Office visit"}], "subject": {"reference": f"Patient/{pid}"},
                     "period": {"start": v.isoformat(), "end": v.isoformat()}})
        encs.append(e["id"])

    # Labs and vitals that respond to treatment.
    t = np.linspace(0, 1, len(visits))
    a1c0 = rng.uniform(7.6, 9.8)
    a1c_end = a1c0 - rng.uniform(-0.3, 1.8)
    sbp0, sbp_end = rng.uniform(142, 162), rng.uniform(122, 142)
    dbp0, dbp_end = rng.uniform(86, 98), rng.uniform(74, 88)
    weight0 = rng.uniform(62, 112)
    height = rng.uniform(1.55, 1.88)
    cr0 = rng.uniform(1.0, 1.25)
    cr_end = cr0 + (rng.uniform(0.35, 0.8) if "ckd3" in conds else rng.uniform(-0.05, 0.08))
    egfr_by_visit: list[tuple[date, float]] = []
    ldl0, ldl_end = rng.uniform(140, 190), rng.uniform(70, 115)
    for i, (v, enc) in enumerate(zip(visits, encs)):
        w = weight0 - rng.uniform(0, 4) * t[i] + rng.normal(0, 0.8)
        if "htn" in conds:
            sbp = sbp0 + (sbp_end - sbp0) * t[i] + rng.normal(0, 4)
            dbp = dbp0 + (dbp_end - dbp0) * t[i] + rng.normal(0, 3)
        else:
            sbp, dbp = rng.normal(124, 6), rng.normal(78, 4)
        ctx.add({"resourceType": "Observation", "id": ctx.new_id("obs"), "status": "final",
                 "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                           "code": "vital-signs"}]}],
                 "code": _coding(LOINC, VITALS["bp"][0], VITALS["bp"][1]),
                 "subject": {"reference": f"Patient/{pid}"}, "encounter": {"reference": f"Encounter/{enc}"},
                 "effectiveDateTime": v.isoformat(),
                 "component": [
                     {"code": _coding(LOINC, VITALS["sbp"][0], VITALS["sbp"][1]),
                      "valueQuantity": {"value": int(round(sbp)), "unit": "mm[Hg]", "system": UCUM, "code": "mm[Hg]"}},
                     {"code": _coding(LOINC, VITALS["dbp"][0], VITALS["dbp"][1]),
                      "valueQuantity": {"value": int(round(dbp)), "unit": "mm[Hg]", "system": UCUM, "code": "mm[Hg]"}}]})
        _obs(ctx, "weight", w, v, enc, 1, VITALS)
        _obs(ctx, "bmi", w / height**2, v, enc, 1, VITALS)
        if "t2dm" in conds:
            _obs(ctx, "a1c", a1c0 + (a1c_end - a1c0) * t[i] + rng.normal(0, 0.15), v, enc, 1)
            _obs(ctx, "glucose", 20 * (a1c0 + (a1c_end - a1c0) * t[i]) - 15 + rng.normal(0, 8), v, enc, 0)
        if "t2dm" in conds or "htn" in conds:
            if i % 2 == 0 or i == len(visits) - 1:
                cr = cr0 + (cr_end - cr0) * t[i] + rng.normal(0, 0.04)
                _obs(ctx, "creatinine", cr, v, enc, 2)
                # eGFR shown as a lab value from the record, not recomputed here.
                egfr = _obs(ctx, "egfr", max(20, 100 / cr**1.15 - 0.4 * (age - 40) + rng.normal(0, 2)), v, enc, 0)
                egfr_by_visit.append((v, egfr["valueQuantity"]["value"]))
        if "hld" in conds and (i % 3 == 0 or i == len(visits) - 1):
            ldl = ldl0 + (ldl_end - ldl0) * t[i] + rng.normal(0, 6)
            hdl = rng.uniform(38, 62)
            trig = rng.uniform(110, 240)
            _obs(ctx, "ldl", ldl, v, enc, 0)
            _obs(ctx, "hdl", hdl, v, enc, 0)
            _obs(ctx, "trig", trig, v, enc, 0)
            _obs(ctx, "chol", ldl + hdl + trig / 5, v, enc, 0)


    # CKD stage 3 is diagnosed at the first eGFR under 60; without one, the patient doesn't have it.
    if "ckd3" in conds:
        low = [v for v, g in egfr_by_visit if g < 60]
        if low:
            onset["ckd3"] = low[0]
        else:
            conds.discard("ckd3")
    for c in sorted(conds):
        code, display = CONDITIONS[c]
        ctx.add({"resourceType": "Condition", "id": ctx.new_id("cond"),
                 "clinicalStatus": _coding("http://terminology.hl7.org/CodeSystem/condition-clinical", "active", "Active"),
                 "verificationStatus": _coding("http://terminology.hl7.org/CodeSystem/condition-ver-status", "confirmed", "Confirmed"),
                 "code": _coding(SNOMED, code, display), "subject": {"reference": f"Patient/{pid}"},
                 "onsetDateTime": onset[c].isoformat()})


    # Medications. Hypertension: lisinopril, sometimes stopped for cough and replaced by amlodipine.
    meds: list[tuple[str, date, date | None, str | None]] = []
    if "t2dm" in conds:
        meds.append(("metformin", visits[0] if rng.random() < 0.5 else onset["t2dm"], None, None))
        if "ckd3" in conds:
            meds.append(("empagliflozin", onset["ckd3"] + timedelta(days=30), None, None))
    if "htn" in conds:
        if rng.random() < 0.45:
            stop_v = visits[min(len(visits) - 2, int(rng.integers(1, 4)))]
            meds.append(("lisinopril", onset["htn"], stop_v, "dry cough"))
            meds.append(("amlodipine", stop_v, None, None))
        else:
            meds.append(("lisinopril", onset["htn"], None, None))
    if "hld" in conds:
        meds.append(("atorvastatin", visits[0], None, None))
    if "asthma" in conds:
        meds.append(("albuterol", onset["asthma"], None, None))
    if "depression" in conds:
        meds.append(("sertraline", onset["depression"], None, None))
    for key, start, stop, reason in meds:
        rx, display, _, dose = MEDICATIONS[key]
        res = {"resourceType": "MedicationRequest", "id": ctx.new_id("med"),
               "status": "stopped" if stop else "active", "intent": "order",
               "medicationCodeableConcept": _coding(RXNORM, rx, display),
               "subject": {"reference": f"Patient/{pid}"}, "authoredOn": start.isoformat(),
               "dosageInstruction": [{"text": dose}]}
        if stop:
            res["extension"] = [{"url": "https://example.org/fhir/StructureDefinition/stopped-on",
                                 "valueDate": stop.isoformat()}]
            res["statusReason"] = {"text": reason}
        ctx.add(res)

    return {"resourceType": "Bundle", "id": f"bundle-{pid}", "type": "collection",
            "meta": {"tag": [{"system": "https://example.org/tags", "code": "synthetic",
                              "display": "Synthetic patient, not a real person"}]},
            "timestamp": f"{as_of.isoformat()}T00:00:00Z", "entry": ctx.entries}


def write_bundle(bundle: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1)
