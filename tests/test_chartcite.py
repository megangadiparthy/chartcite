import json
from datetime import date
from pathlib import Path

import pytest

from chartcite.evaluate import run
from chartcite.facts import build_facts
from chartcite.inject import INJECTORS, inject
from chartcite.llm import complete
from chartcite.summarize import build_prompt, template_summary
from chartcite.synth import make_patient
from chartcite.verify import find_dates, split_sentences, verify
from chartcite.viewer import render

DATA = Path(__file__).parent / "data" / "freeform_summaries.json"


@pytest.fixture(scope="module")
def demo():
    bundle = make_patient(1074)   # diabetes, CKD 3, hyperlipidemia, stopped lisinopril, latex allergy
    return bundle, build_facts(bundle)


def ids(facts, kind):
    return [f for f in facts if f.kind == kind]


# --- synthetic FHIR ---------------------------------------------------------------

def test_bundle_is_fhir_shaped_and_deterministic():
    a, b = make_patient(5), make_patient(5)
    assert a == b
    assert a["resourceType"] == "Bundle" and a["type"] == "collection"
    types = {e["resource"]["resourceType"] for e in a["entry"]}
    assert {"Patient", "Condition", "Encounter", "Observation", "MedicationRequest"} <= types
    for e in a["entry"]:
        r = e["resource"]
        if r["resourceType"] == "Observation":
            assert r["code"]["coding"][0]["system"] == "http://loinc.org"
            assert r["subject"]["reference"].startswith("Patient/")


def test_ckd_onset_matches_first_low_egfr():
    for seed in range(1000, 1060):
        facts = build_facts(make_patient(seed))
        ckd = [f for f in facts if f.kind == "condition" and "cond:ckd3" in f.concepts]
        if ckd:
            egfr = [f for f in facts if f.kind == "observation" and "lab:egfr" in f.concepts]
            assert ckd[0].when == next(f.when for f in egfr if f.value < 60)


# --- facts ----------------------------------------------------------------------

def test_facts_have_ids_and_trends(demo):
    _, facts = demo
    assert facts[0].kind == "patient" and facts[0].id == "F1"
    a1c = next(f for f in facts if f.kind == "trend" and "lab:a1c" in f.concepts)
    assert a1c.id.startswith("T") and a1c.direction == "down" and len(a1c.sources) >= 2
    stopped = [f for f in ids(facts, "medication") if f.status == "stopped"]
    assert stopped and "dry cough" in stopped[0].text


# --- verifier: correct text passes ------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_template_summaries_pass(demo, seed):
    _, facts = demo
    rep = verify(template_summary(facts, seed=seed), facts)
    assert not rep.flagged, [(s.text, [i.detail for i in s.issues]) for s in rep.flagged]
    assert not rep.missing


def test_freeform_summaries_pass():
    data = json.loads(DATA.read_text())["summaries"]
    for seed, text in data.items():
        rep = verify(text, build_facts(make_patient(int(seed))))
        assert not rep.flagged, (seed, [(s.text, [i.detail for i in s.issues]) for s in rep.flagged])


# --- verifier: specific errors ------------------------------------------------------

def check(facts, sentence):
    return verify(sentence, facts).sentences[0]


def test_flags_uncited_and_unknown_citations(demo):
    _, facts = demo
    assert "uncited" in {i.kind for i in check(facts, "He has hypertension.").issues}
    assert "bad_citation" in {i.kind for i in check(facts, "He has hypertension [F999].").issues}


def test_number_must_match_cited_fact_and_item(demo):
    _, facts = demo
    cr = next(f for f in reversed(facts) if f.kind == "observation" and "lab:creatinine" in f.concepts)
    eg = next(f for f in reversed(facts) if f.kind == "observation" and "lab:egfr" in f.concepts)
    ok = f"Creatinine was {cr.value:.2f} mg/dL with an eGFR of {eg.value:.0f} [{cr.id}][{eg.id}]."
    assert check(facts, ok).ok
    swapped = f"Creatinine was {eg.value:.0f} mg/dL with an eGFR of {cr.value:.2f} [{cr.id}][{eg.id}]."
    assert any(i.kind == "number" for i in check(facts, swapped).issues)


def test_drug_and_diagnosis_must_be_in_cited_facts(demo):
    _, facts = demo
    met = next(f for f in ids(facts, "medication") if "med:metformin" in f.concepts)
    assert check(facts, f"He takes metformin ER 500 mg [{met.id}].").ok
    assert any(i.kind == "term" for i in check(facts, f"He takes glipizide 500 mg [{met.id}].").issues)
    assert any(i.kind == "term" for i in check(facts, f"He has atrial fibrillation [{met.id}].").issues)


def test_status_and_direction(demo):
    _, facts = demo
    lis = next(f for f in ids(facts, "medication") if "med:lisinopril" in f.concepts)
    assert any(i.kind == "status" for i in check(facts, f"He currently takes lisinopril 10 mg [{lis.id}].").issues)
    tr = next(f for f in facts if f.kind == "trend" and "lab:a1c" in f.concepts)
    first, last = tr.value["first"], tr.value["last"]
    assert check(facts, f"HbA1c fell from {first:.1f}% to {last:.1f}% [{tr.id}].").ok
    issues = check(facts, f"HbA1c rose from {first:.1f}% to {last:.1f}% [{tr.id}].").issues
    assert any(i.kind == "direction" for i in issues)


def test_direction_is_scoped_per_lab():
    facts = build_facts(make_patient(3001))
    s = "LDL decreased from 164 to 113 mg/dL, while HDL rose from 44 to 56 mg/dL [T6][T7]."
    assert check(facts, s).ok


def test_dates_bind_to_their_item():
    facts = build_facts(make_patient(3001))   # hypertension 2020-04, hyperlipidemia 2021-01
    good = "Hypertension was first noted in April 2020, and hyperlipidemia in Jan 2021 [F2][F3]."
    bad = "Hyperlipidemia was first noted in April 2020, and hypertension in Jan 2021 [F2][F3]."
    assert check(facts, good).ok
    assert any(i.kind == "date" for i in check(facts, bad).issues)


def test_no_allergy_claim_checked_against_record(demo):
    _, facts = demo                      # this patient has a latex allergy
    assert any(i.kind == "contradicts_record" for i in check(facts, "No known allergies [F1].").issues)


def test_wrong_name(demo):
    _, facts = demo
    pt = facts[0].value
    assert check(facts, f"{pt['given']} {pt['family']} is a {pt['age']}-year-old man [F1].").ok
    assert any(i.kind == "name" for i in check(facts, f"Dana {pt['family']} is a {pt['age']}-year-old man [F1].").issues)


def test_coverage_reports_unmentioned_allergy(demo):
    _, facts = demo
    text = template_summary(facts, seed=0)
    text = " ".join(s for s in split_sentences(text) if not s.startswith("Allergies"))
    assert any(f.kind == "allergy" for f in verify(text, facts).missing)


# --- parsing ---------------------------------------------------------------------

def test_sentence_splitting_handles_abbreviations_and_trailing_citations():
    parts = split_sentences("Ms. Varga has hypertension. [F2] HbA1c was 7.9% [T1, T2].")
    assert parts == ["Ms. Varga has hypertension [F2].", "HbA1c was 7.9% [T1][T2]."]


def test_date_formats():
    found = [(d, p) for _, _, d, p, _ in find_dates("on 2026-07-02, Sep 9, 2025, March 2024 and since 2019")]
    assert found == [(date(2026, 7, 2), "day"), (date(2025, 9, 9), "day"), (date(2024, 3, 1), "month"),
                     (date(2019, 1, 1), "year")]


# --- injection evaluation ---------------------------------------------------------

def test_every_injector_breaks_the_sentence_it_says(demo):
    _, facts = demo
    text = template_summary(facts, seed=2)
    for kind in INJECTORS:
        out = inject(text, facts, kind, seed=1)
        if out:
            assert out[0] != text, kind


def test_small_evaluation_runs():
    table, extra = run(patients=5, variants=1)
    assert extra["clean"]["false_flags"] == 0
    designed = table[table.designed_for]
    assert (designed["caught"] >= 0.8).all()


# --- LLM harness (no network) -------------------------------------------------------

def test_llm_clients_build_requests_and_parse_responses(demo):
    _, facts = demo
    prompt = build_prompt(facts)
    assert "[F1]" in prompt and "End EVERY sentence" in prompt
    seen = {}

    def fake(url, headers, body):
        seen["url"], seen["headers"], seen["body"] = url, headers, body
        if "anthropic" in url:
            return {"content": [{"type": "text", "text": "Summary [F1]."}]}
        return {"candidates": [{"content": {"parts": [{"text": "Summary [F1]."}]}}]}

    assert complete(prompt, "anthropic", "some-model", transport=fake, api_key="k") == "Summary [F1]."
    assert seen["headers"]["x-api-key"] == "k" and seen["body"]["model"] == "some-model"
    assert complete(prompt, "gemini", "some-model", transport=fake, api_key="k") == "Summary [F1]."
    assert "some-model:generateContent" in seen["url"]


def test_viewer_renders(demo):
    _, facts = demo
    page = render(verify(template_summary(facts), facts), facts)
    assert "<script" in page and '"F1"' in page and "</script>" in page
