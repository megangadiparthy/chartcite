"""Clinical terms the verifier recognises, mapped to concept keys.

The lexicon deliberately includes terms that are NOT in a given patient's
record (other drugs, other diseases): spotting those in a summary is how the
verifier catches a swapped drug or an invented diagnosis. A term that is not
in this list is not checked, which is the main blind spot (see README).
"""

from __future__ import annotations

import re

# surface form -> concept keys it asserts
TERMS: dict[str, tuple[str, ...]] = {}


def _add(concepts: tuple[str, ...], *surfaces: str) -> None:
    for s in surfaces:
        TERMS[s.lower()] = concepts


# Conditions (in the generator)
_add(("cond:t2dm", "cond:diabetes"), "type 2 diabetes mellitus", "type 2 diabetes", "t2dm", "t2d")
_add(("cond:diabetes",), "diabetes", "diabetic")
_add(("cond:htn",), "essential hypertension", "hypertension", "high blood pressure", "htn")
_add(("cond:hld",), "hyperlipidemia", "high cholesterol", "dyslipidemia", "hld")
_add(("cond:asthma",), "asthma")
_add(("cond:ckd3", "cond:ckd"), "chronic kidney disease stage 3", "ckd stage 3", "stage 3 ckd", "ckd 3",
     "stage 3 chronic kidney disease", "ckd3")
_add(("cond:ckd",), "chronic kidney disease", "ckd", "kidney disease")
_add(("cond:depression",), "depressive disorder", "depression")
# Conditions a summary might invent
for key, *names in [
    ("afib", "atrial fibrillation", "afib", "a-fib"), ("hf", "heart failure", "chf", "congestive heart failure"),
    ("copd", "copd", "chronic obstructive pulmonary disease"), ("cad", "coronary artery disease", "cad"),
    ("mi", "myocardial infarction", "heart attack"), ("stroke", "stroke"), ("hypothyroid", "hypothyroidism"),
    ("t1dm", "type 1 diabetes"), ("oa", "osteoarthritis"), ("gerd", "gerd", "acid reflux"),
    ("anxiety", "anxiety disorder", "anxiety"), ("obesity", "obesity"), ("cancer", "cancer"),
    ("osa", "sleep apnea", "obstructive sleep apnea"), ("ckd4", "ckd stage 4", "stage 4 ckd"),
]:
    _add((f"cond:{key}",), *names)

# Medications (in the generator)
_add(("med:metformin",), "metformin er", "metformin", "glucophage")
_add(("med:lisinopril",), "lisinopril")
_add(("med:amlodipine",), "amlodipine")
_add(("med:atorvastatin",), "atorvastatin", "lipitor")
_add(("med:empagliflozin",), "empagliflozin", "jardiance")
_add(("med:albuterol",), "albuterol")
_add(("med:sertraline",), "sertraline", "zoloft")
# Medications a summary might swap in
for name in ["losartan", "hydrochlorothiazide", "simvastatin", "rosuvastatin", "glipizide", "sitagliptin",
             "semaglutide", "insulin glargine", "insulin", "warfarin", "apixaban", "levothyroxine", "omeprazole",
             "gabapentin", "metoprolol", "furosemide", "prednisone", "fluoxetine", "montelukast", "dapagliflozin",
             "valsartan", "carvedilol", "escitalopram", "pravastatin"]:
    _add((f"med:{name.replace(' ', '_')}",), name)

# Allergens
_add(("allergen:penicillin",), "penicillin")
_add(("allergen:latex",), "latex")
for name in ["sulfa", "peanut", "peanuts", "shellfish", "codeine", "aspirin", "amoxicillin"]:
    _add((f"allergen:{name.rstrip('s')}",), name)

# Labs and vitals
_add(("lab:a1c",), "hemoglobin a1c", "hba1c", "a1c")
_add(("lab:glucose",), "fasting glucose", "glucose", "blood sugar")
_add(("lab:creatinine",), "creatinine")
_add(("lab:egfr",), "egfr", "gfr")
_add(("lab:ldl",), "ldl cholesterol", "ldl")
_add(("lab:hdl",), "hdl cholesterol", "hdl")
_add(("lab:trig",), "triglycerides", "triglyceride")
_add(("lab:chol",), "total cholesterol")
_add(("vital:bp",), "blood pressure", "bp")
_add(("vital:bmi",), "body mass index", "bmi")
_add(("vital:weight",), "weight", "body weight")
for name in ["potassium", "sodium", "tsh", "hemoglobin", "platelets", "heart rate", "temperature",
             "oxygen saturation", "albumin"]:
    _add((f"lab:{name.replace(' ', '_')}",), name)

# Sex words (checked only against the patient fact)
_add(("sex:female",), "woman", "female")
_add(("sex:male",), "man", "male")

# Lab direction: which way is "better"
LOWER_IS_BETTER = {"lab:a1c", "lab:glucose", "lab:creatinine", "lab:ldl", "lab:trig", "lab:chol",
                   "vital:bp", "vital:bmi", "vital:weight"}
HIGHER_IS_BETTER = {"lab:egfr", "lab:hdl"}

_PATTERN = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in sorted(TERMS, key=len, reverse=True)) + r")(?![a-z0-9])"
)


def find_terms(text: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    """Longest-match terms in ``text``: (start, end, surface, concepts)."""
    low = text.lower()
    return [(m.start(), m.end(), m.group(1), TERMS[m.group(1)]) for m in _PATTERN.finditer(low)]


UNITS = {
    "%": "%", "mg/dl": "mg/dL", "mmhg": "mmHg", "mm hg": "mmHg", "kg/m2": "kg/m2", "kg/m²": "kg/m2",
    "kg": "kg", "ml/min/1.73m2": "mL/min/1.73m2", "ml/min/1.73 m2": "mL/min/1.73m2", "ml/min": "mL/min/1.73m2",
    "mg": "mg", "mcg": "mcg", "mmol/l": "mmol/L", "lb": "lb", "lbs": "lb", "mmol/mol": "mmol/mol",
}
_UNIT_PATTERN = re.compile(
    r"(?<![a-z])(" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + r")(?![a-z0-9])"
)


def find_units(text: str) -> list[tuple[int, int, str]]:
    low = text.lower()
    return [(m.start(), m.end(), UNITS[m.group(1)]) for m in _UNIT_PATTERN.finditer(low)]
