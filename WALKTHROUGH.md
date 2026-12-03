# ChartCite walkthrough

Read this before you talk about ChartCite in an interview. You should be able to explain every decision here in your own words.

## The 30-second version

"LLM summaries of patient records are only useful if a clinician can trust them without re-reading the chart. I made the summary checkable: the record becomes a numbered fact table, the model has to cite a fact for every sentence, and a rule-based verifier checks each sentence's numbers, dates, drugs, diagnoses, statuses and trends against the facts it cites. On planted errors it catches 93 to 100% of each type it was designed for, with no false alarms on correct summaries. The most useful result was a failure: when I wrote summaries in a looser, LLM-like style, it falsely flagged 4 of 24 correct sentences, which showed me two design bugs. I fixed them and I'm upfront that the real test is LLM output reviewed by a person."

## Walk the code in this order

1. **`synth.py`**: why a generator: real records can't be shared, and public synthetic tools are heavy. Point out the clinical coherence: CKD stage 3 is dated to the first eGFR under 60, lisinopril is stopped for cough (a classic ACE-inhibitor side effect) and replaced by amlodipine. Codes: SNOMED CT for conditions, LOINC for labs, RxNorm for drugs.
2. **`facts.py`**: one fact per checkable statement, each with an ID and machine-readable parts (concepts, numbers, dates, units, status, value–date pairs). Trend facts (`T…`) are derived from several results and keep links back to every one.
3. **`summarize.py`**: the template summarizer varies phrasing and date formats on purpose, so the verifier is tested against more than one way of saying something. The LLM prompt tells the model to use only the facts and cite every sentence.
4. **`verify.py`**: the core. Walk one sentence through it: split off citations, find dates, find clinical terms (longest match first), find units, then numbers in what's left. Each number and date is tied to the nearest lab, drug or diagnosis written before it.
5. **`inject.py` and `evaluate.py`**: how it's measured, including the two error types it's not built for.
6. **`viewer.py`**: what a clinician would actually see.

## Design decisions you'll be asked about

**Why cite facts instead of asking the LLM to be accurate?** You can't verify "be accurate". You can verify "this sentence says 8.4% and cites T4; does T4 contain 8.4?" Citations turn a trust problem into a lookup problem, and they let a reader jump straight to the source.

**Why rules and not a second LLM as the checker?** Rules are deterministic, fast, explainable ("37.6 is not in the cited facts"), and can't hallucinate. The cost is coverage: they can't judge interpretation. The natural next step is a hybrid: rules for everything checkable, a model only for what's left, with its verdicts labelled as less certain.

**Why does the vocabulary include drugs the patient doesn't take?** That's how a swap is caught. If "losartan" appears and no cited fact mentions losartan, it's flagged. A term outside the vocabulary isn't checked at all, which is the main blind spot.

**Why tie numbers and dates to the item before them?** Without it, "creatinine 56, eGFR 1.57" passes, because both numbers are in the cited facts. That's a dangerous error: swapped values.

**Why a coverage check?** A verifier that only checks what's said rewards a summary that says nothing. Leaving out a penicillin allergy is as dangerous as inventing one.

**Why are 0% rows in the results table?** To show the blind spots honestly. A reviewer trusts a table that includes its failures.

**What did the free-form test teach you?** That my templates were too predictable. Writing like an LLM exposed two bugs: direction words leaking across a sentence ("LDL decreased while HDL rose"), and a value wrongly tied to the date after "between". A third bug, dates not tied to their diagnosis, showed up when a data change made two of those sentences wrong and the verifier still passed them. Say clearly that because those summaries informed fixes, they're no longer a held-out test.

**Why FHIR?** FHIR R4 is the standard for exchanging health records: US certified EHRs expose FHIR APIs, and cloud health platforms (including Google Cloud's Healthcare API) store it. Working from FHIR means this could sit on top of a real record feed.

## Questions to expect, and honest answers

- *How would you measure it on real LLM output?* Generate summaries for 20 to 50 patients with two models, run the verifier, and have a person label every sentence correct or incorrect. Report the verifier's precision (flags that are real errors) and recall (real errors flagged), plus each model's error rate by type.
- *What about free-text notes?* The facts come only from structured data. Notes would need extraction first (for example a model pulling medications from text), with each extracted fact citing the note span it came from.
- *Real records are messy.* Duplicate medication entries, conflicting statuses, units like mmol/L. You'd normalise units, deduplicate, and when facts conflict, show both instead of picking one.
- *Latency and cost?* The verifier is pure Python and runs in milliseconds per summary. The LLM call dominates.
- *Privacy?* Synthetic data only. Real data needs de-identification or a model covered by the right agreements (a BAA under HIPAA), and audit logging.
- *Where does this go wrong clinically?* A summary can be fully cited and still mislead through emphasis or omission. The verifier checks truth, not judgement. That's why the clinician stays in the loop.

## Things to try next

1. Run `chartcite summarize --llm` for 20 patients with two models, label the sentences by hand, and add the precision/recall table to the README.
2. Fix the "between" range reversal.
3. Add a small LLM-based check for interpretive sentences, clearly labelled as lower confidence.
