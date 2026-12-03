# ChartCite

**Clinical summaries where every sentence cites the record, and a verifier checks each one.**

Language models can turn a long patient record into a paragraph a clinician reads in thirty seconds. The problem is trust: one wrong dose, a flipped lab trend or an invented diagnosis can do real harm, and nobody has time to re-read the chart to check. ChartCite makes the summary checkable:

1. **Facts.** A FHIR R4 record (the format hospital systems and cloud health APIs exchange) becomes a numbered table of facts: `[F9] Medication: atorvastatin 80 MG Oral Tablet (RxNorm 259255) ... active`, `[T8] LDL trend: 152 on 2024-04-22 to 84 on 2026-07-02 (down, 4 results)`.
2. **Cited summary.** The summarizer, a template or any LLM, must end every sentence with the IDs of the facts behind it.
3. **Verifier.** Every sentence is checked against the facts it cites: numbers, dates, units, drug and diagnosis names, medication status, the direction of trends, the patient's name, and "no allergies" claims against the whole record. A coverage check lists allergies, active medications and diagnoses the summary never mentions.
4. **Viewer.** One HTML page: flagged sentences are underlined with the reason, and clicking a citation opens the exact FHIR resource behind it.

```mermaid
flowchart LR
    A[FHIR R4 record] --> B[Numbered facts<br/>F1, F2 ... T1 trends]
    B --> C[Summary<br/>template or LLM]
    C --> D[Verifier<br/>sentence by sentence]
    B --> D
    D --> E[Viewer: flags with reasons,<br/>citations open the source]
```

![The viewer with three planted errors caught](docs/viewer.png)

*A correct summary with three planted errors (a swapped drug, a flipped LDL trend, a changed BMI). Open `examples/summary_with_errors_report.html` to click through it.*

## Results

The verifier was tested by planting one error at a time into correct summaries for 100 synthetic patients, each written in 3 phrasing variants (300 summaries, 2,637 sentences).

| Planted error | Trials | Caught |
|---|---|---|
| Changed number (dose, lab value, vital) | 300 | 99.7% |
| Shifted date | 300 | 99.7% |
| Swapped drug | 300 | 100% |
| Swapped diagnosis | 300 | 100% |
| Flipped trend ("fell" → "rose") | 291 | 100% |
| Flipped medication status ("stopped" → "started") | 300 | 100% |
| Changed unit | 300 | 100% |
| Two values swapped within a sentence (creatinine ↔ eGFR) | 300 | 100% |
| Two dates swapped within a sentence | 246 | 97.6% |
| Citation removed | 300 | 100% |
| Wrong fact cited | 300 | 93.0% |
| Invented diagnosis sentence | 300 | 100% |
| Wrong patient name | 300 | 100% |
| Allergy or medication dropped from the summary (coverage check) | 288 | 100% |
| **Not designed to catch:** unsupported judgement ("control is excellent") | 300 | **0%** |
| **Not designed to catch:** wrong reason for stopping a drug | 93 | **0%** |

**False alarms on correct summaries: 0 of 2,637 sentences.** That number is flattering, because those summaries come from my own templates. The more honest test is below.

### What freer writing exposed

The templates are predictable, and an LLM is not. So I hand-wrote correct summaries for three new patients in the looser style an LLM uses ("LDL decreased from 164 to 113 mg/dL, while HDL rose from 44 to 56"), and ran the verifier on them once before changing anything.

**It falsely flagged 4 of 24 correct sentences.** Two causes:

- **Direction words leaked across a sentence.** "LDL decreased ... while HDL rose" was read as a claim that both went down. Fix: each lab owns the text from where it is named up to the next lab.
- **"Between" ranges.** "141/78 mmHg between April 2024 and August 2026" paired 78 with April 2024. Fix: a value is not tied to a date that follows "between".

Later, a data change turned two of those sentences into real errors (two diagnoses with each other's onset dates), and the verifier still passed them, because it only checked that each date appeared *somewhere* in the cited facts. Dates are now tied to the nearest diagnosis, drug or lab before them, like numbers already were.

After the fixes, the free-form set has 0 false flags. Planting errors into it catches every type at 93–100%, except swapped dates (67%): reversing "between April 2024 and August 2026" isn't caught. Those three summaries are now part of the test suite, so they are no longer a fair held-out test. **The real test is LLM output reviewed by a person**, and the harness for that is built: see *Run it with an LLM* below.

## How the checks work

| Check | Rule |
|---|---|
| Citations | Every sentence cites at least one fact, and every cited ID exists. |
| Numbers | Each number must appear in a cited fact at the precision written (7.9 matches 7.94; 8 matches 7.9), and in a fact about the lab, vital or drug written just before it. A number followed by a date must be that result on that date. "142/84" must be one reading, in that order. |
| Dates | Day, month or year precision; ISO, "Sep 9, 2025", "September 2025", "since 2019". Tied to the item written before it. |
| Terms | A vocabulary of diagnoses, drugs, allergens and labs, including many the patient *doesn't* have, so a swapped or invented one is caught. Longest match first, so "type 2 diabetes" is one term. |
| Status | "stopped", "current", "started on <date>" must agree with the medication record. |
| Direction | "fell", "rose", "improved", "stable", per lab, against the cited trend; "improved" means down for HbA1c and up for eGFR; "from X to Y" must go the stated way. |
| Negatives | "No known allergies" is checked against the whole record, not just the citation. |
| Coverage | Allergies, active medications and active diagnoses that the summary never names. |

Everything is rules, no model, so every flag comes with a reason a clinician can read, and the verifier can't hallucinate.

## Run it

```bash
pip install -e .                          # Python 3.10+, numpy, pandas
chartcite demo                            # build the example files in examples/
chartcite synth --seed 42 --out p.json    # a synthetic FHIR R4 patient
chartcite facts p.json                    # its numbered fact table
chartcite summarize p.json --out s.txt    # template summary with citations
chartcite verify p.json s.txt --html report.html
chartcite evaluate                        # reproduce the tables above (seconds)
python -m pytest                          # 25 tests
```

### Run it with an LLM

```bash
export GEMINI_API_KEY=...     # or ANTHROPIC_API_KEY
chartcite summarize p.json --llm gemini --model <model-name> --out llm.txt
chartcite verify p.json llm.txt --html llm_report.html
```

`chartcite summarize p.json --prompt-only` prints the exact prompt, so you can also paste it into any chat app, save the reply to a file and verify that. The clients use only the standard library and are tested without network access; model names are passed in because they change often.

The experiment worth running next: 20 patients × 2 models, verify every summary, then hand-label each flagged and unflagged sentence as right or wrong. That gives the verifier's real precision and recall on LLM text, and tells you how often each model makes each kind of error.

## About the data

Every patient is generated by `chartcite/synth.py`; none is real. Charts are small but coherent: conditions with onset dates, the drugs that go with them (lisinopril sometimes stopped for a dry cough and replaced by amlodipine), HbA1c, LDL and blood pressure that improve on treatment, creatinine that rises and eGFR that falls in kidney disease, with chronic kidney disease stage 3 dated to the first eGFR under 60. Conditions use SNOMED CT codes, labs and vitals LOINC, and four drugs RxNorm; other drugs carry text only, as real records often do.

## Limitations

- **Rules don't understand medicine.** Clinical judgement ("well controlled", "no changes needed") passes unchecked, and so does free text the vocabulary doesn't cover (reasons, symptoms, relative dates like "last spring"). These appear as 0% in the table on purpose.
- **Precision over recall.** The coverage check only asks whether required items are named, not whether everything important is said.
- **Template-shaped evaluation.** Error injection measures known error types. Real LLM errors need human labels (above).
- **Synthetic records are clean.** Real charts have duplicates, conflicting entries, free-text notes and unit variants.
- **Not for real patient data as is.** Sending real records to an LLM API needs the agreements your organisation requires (for example a BAA under HIPAA).

## Layout

```
chartcite/synth.py       synthetic FHIR R4 bundles
chartcite/facts.py       bundle -> numbered facts (+ derived trends)
chartcite/vocab.py       clinical terms -> concepts; units
chartcite/summarize.py   template summarizer (phrasing variants) and the LLM prompt
chartcite/llm.py         Anthropic and Gemini clients (bring your own key)
chartcite/verify.py      sentence checks and coverage
chartcite/inject.py      planted errors, including ones it can't catch
chartcite/evaluate.py    the evaluation above
chartcite/viewer.py      the interactive HTML report
examples/                a patient, its facts, the prompt, summaries and reports
WALKTHROUGH.md           design decisions and questions to expect
```

MIT licensed.
