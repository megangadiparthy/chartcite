"""Command line: synth, summarize, verify, evaluate, demo."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .evaluate import run as run_eval, run_freeform
from .facts import build_facts, fact_table
from .inject import inject
from .summarize import build_prompt, llm_summary, template_summary
from .synth import make_patient, write_bundle
from .verify import verify
from .viewer import render

DEMO_SEED = 1074


def _facts(path: str):
    return build_facts(json.loads(Path(path).read_text()))


def _print_report(rep) -> None:
    for s in rep.sentences:
        mark = "ok  " if s.ok else "FLAG"
        print(f"[{mark}] {s.text}")
        for i in s.issues:
            print(f"         - {i.detail}")
    for f in rep.missing:
        print(f"[MISS] not mentioned: {f.id} {f.text}")
    print(f"\n{len(rep.sentences) - len(rep.flagged)}/{len(rep.sentences)} sentences supported, "
          f"{len(rep.missing)} required facts not mentioned")


def cmd_synth(a) -> int:
    write_bundle(make_patient(a.seed), a.out)
    print(f"Wrote synthetic patient {a.seed} to {a.out}")
    return 0


def cmd_facts(a) -> int:
    print(fact_table(_facts(a.bundle)))
    return 0


def cmd_summarize(a) -> int:
    facts = _facts(a.bundle)
    if a.prompt_only:
        print(build_prompt(facts))
        return 0
    text = llm_summary(facts, a.llm, a.model) if a.llm else template_summary(facts, seed=a.seed)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_verify(a) -> int:
    facts = _facts(a.bundle)
    text = Path(a.summary).read_text(encoding="utf-8")
    rep = verify(text, facts)
    _print_report(rep)
    if a.html:
        Path(a.html).write_text(render(rep, facts, title="ChartCite", subtitle=Path(a.summary).name), encoding="utf-8")
        print(f"Report: {a.html}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    return 0 if not rep.flagged and not rep.missing else 2


def cmd_evaluate(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table, extra = run_eval(patients=a.patients, variants=a.variants)
    free_path = Path(__file__).resolve().parent.parent / "tests" / "data" / "freeform_summaries.json"
    free = run_freeform(json.loads(free_path.read_text())["summaries"]) if free_path.exists() else None
    payload = {"table": table.to_dict(orient="records"), **extra}
    if free is not None:
        payload["freeform_table"] = free.to_dict(orient="records")
    (out / "verifier_eval.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(table.to_string(index=False))
    if free is not None:
        print("\nOn hand-written free-form summaries:")
        print(free.to_string(index=False))
    c = extra["clean"]
    print(f"\nCorrect summaries: {c['summaries']} ({c['sentences']} sentences), "
          f"{c['false_flags']} sentences falsely flagged, {c['false_missing']} false 'not mentioned'.")
    return 0


def cmd_demo(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = make_patient(DEMO_SEED)
    write_bundle(bundle, str(out / "patient.json"))
    facts = build_facts(bundle)
    (out / "facts.txt").write_text(fact_table(facts) + "\n", encoding="utf-8")
    (out / "llm_prompt.txt").write_text(build_prompt(facts) + "\n", encoding="utf-8")
    clean = template_summary(facts, seed=1)
    (out / "summary.txt").write_text(clean + "\n", encoding="utf-8")
    rep = verify(clean, facts)
    (out / "summary_report.html").write_text(
        render(rep, facts, "ChartCite: a correct summary", "Synthetic patient · every sentence checked"), encoding="utf-8")

    # The same summary with three planted errors.
    broken, used = clean, set()
    for kind in ["Swapped drug", "Flipped trend", "Changed number"]:
        for seed in range(50):            # put each error in a different sentence
            res = inject(broken, facts, kind, seed=seed)
            if res and res[1] not in used:
                broken, _ = res
                used.add(res[1])
                break
    (out / "summary_with_errors.txt").write_text(broken + "\n", encoding="utf-8")
    rep2 = verify(broken, facts)
    (out / "summary_with_errors_report.html").write_text(
        render(rep2, facts, "ChartCite: three planted errors", "Same summary with a changed number, a swapped drug and a flipped trend"),
        encoding="utf-8")
    print("Correct summary:")
    _print_report(rep)
    print("\nWith planted errors:")
    _print_report(rep2)
    print(f"\nWrote {out}/patient.json, facts.txt, llm_prompt.txt, summary*.txt and *_report.html")
    return 0


def _grader_fn(a):
    from .grader import api_complete
    if getattr(a, "dry_run", False):
        return lambda prompt: '{"sentences": [], "not_mentioned": []}'   # every verdict comes back empty
    return api_complete(a.provider, a.model)


def cmd_grade(a) -> int:
    from .grader import Cache, combine, grade
    facts = _facts(a.bundle)
    text = Path(a.summary).read_text(encoding="utf-8")
    llm = grade(text, facts, _grader_fn(a), a.model, Cache(a.cache) if a.cache else None)
    if llm.error:
        print(f"Grader response could not be parsed: {llm.error}", file=sys.stderr)
        return 1
    rep = combine(verify(text, facts), llm)
    _print_report(rep)
    if llm.not_mentioned:
        print(f"LLM grader says not mentioned: {', '.join(llm.not_mentioned)}")
    if a.html:
        Path(a.html).write_text(render(rep, facts, title="ChartCite: rules + LLM grader", subtitle=Path(a.summary).name),
                                encoding="utf-8")
        print(f"Report: {a.html}")
    return 0 if not rep.flagged else 2


def cmd_grade_eval(a) -> int:
    from .grader import Cache, api_complete
    from .grader_eval import build_trials, patient_facts, review_set, run_trials, score
    from .grader import build_prompt as grader_prompt
    from .verify import split_sentences

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trials = build_trials(a.patients)
    chars = sum(len(grader_prompt(split_sentences(t.summary), patient_facts(t.patient))) for t in trials)
    calls = len(trials) + 2 * a.review
    print(f"{len(trials)} labelled summaries ({a.patients} held-out patients) + {a.review} LLM-written summaries: "
          f"about {calls} calls and {chars // 4 + a.review * 1500:,} input tokens to {a.model}.")
    if a.dry_run:
        print("Dry run: no API calls; every verdict comes back empty, nothing is written to results/.")
    grader = _grader_fn(a)
    cache = None if a.dry_run else Cache(out / "grader_cache.jsonl")
    if cache is not None:
        print(f"{len(cache)} responses already cached (they are reused, not re-bought).")
    results = run_trials(trials, grader, a.model, cache, workers=a.workers, progress=print)
    s = score(results)
    s["model"] = a.model
    s["patients"] = a.patients
    if a.review:
        writer_model = a.writer_model or a.model
        writer = (lambda p: "Placeholder. [F1]") if a.dry_run else api_complete(a.provider, writer_model, max_tokens=900)
        rs = review_set(a.review, writer, writer_model, grader, a.model, cache)
        s["llm_written"] = {
            "summaries": len(rs),
            "sentences": sum(len(x["sentences"]) for x in rs),
            "rules_flagged": sum(not y["rules_ok"] for x in rs for y in x["sentences"]),
            "llm_flagged": sum(y["llm_supported"] is False for x in rs for y in x["sentences"]),
            "both_flagged": sum((not y["rules_ok"]) and y["llm_supported"] is False for x in rs for y in x["sentences"]),
        }
        if not a.dry_run:
            (out / "review_set.json").write_text(json.dumps(rs, indent=2), encoding="utf-8")
    if not a.dry_run:
        name = "grader_eval_" + "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in a.model) + ".json"
        (out / name).write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {out / name}")
    _print_grader_table(s)
    return 0


def _print_grader_table(s: dict) -> None:
    print(f"\n{'Planted error':45} {'n':>4} {'rules':>6} {'LLM':>6} {'either':>7}")
    for r in s["table"]:
        print(f"{r['error'][:45]:45} {r['trials']:>4} {r['rules']:>6.0%} {r['llm']:>6.0%} {r['either']:>7.0%}")
    c, sl = s["clean"], s["sentence_level"]
    print(f"\nCorrect summaries: {c.get('summaries', 0)} ({c.get('sentences', 0)} sentences). False flags: "
          f"rules {c.get('rules_false_flags', 0)}, LLM {c.get('llm_false_flags', 0)}. "
          f"Unanswered sentences: {c.get('unanswered', 0)}; unparseable responses: {c.get('parse_errors', 0)}.")
    for k in ("rules", "llm", "either"):
        m = sl[k]
        print(f"  {k:6} precision {m['precision']}, recall {m['recall']}, false-alarm rate {m['false_alarm_rate']}")
    print(f"  agreement between rules and LLM (Cohen's kappa): {sl['kappa_rules_vs_llm']}")
    if "llm_written" in s:
        w = s["llm_written"]
        print(f"\nLLM-written summaries: {w['summaries']} ({w['sentences']} sentences); flagged by rules "
              f"{w['rules_flagged']}, by the LLM grader {w['llm_flagged']}, by both {w['both_flagged']}.")


def cmd_agreement(a) -> int:
    from .grader_eval import agreement
    review = json.loads(Path(a.review_set).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    res = agreement(review, labels)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="chartcite", description="Clinical summaries where every sentence cites the record.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="write a synthetic FHIR R4 patient bundle")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default="patient.json")
    s.set_defaults(fn=cmd_synth)
    s = sub.add_parser("facts", help="print the numbered fact table for a bundle")
    s.add_argument("bundle")
    s.set_defaults(fn=cmd_facts)
    s = sub.add_parser("summarize", help="write a cited summary (template, or an LLM with your key)")
    s.add_argument("bundle")
    s.add_argument("--llm", choices=["anthropic", "gemini"])
    s.add_argument("--model", help="model name for --llm")
    s.add_argument("--seed", type=int, default=0, help="phrasing variant for the template summarizer")
    s.add_argument("--prompt-only", action="store_true", help="print the LLM prompt and stop")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_summarize)
    s = sub.add_parser("verify", help="check a summary against the bundle it summarizes")
    s.add_argument("bundle")
    s.add_argument("summary", help="text file with the summary (any source, e.g. pasted from a chat)")
    s.add_argument("--html", help="write the interactive report here")
    s.add_argument("--json", help="write machine-readable results here")
    s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("evaluate", help="plant errors in correct summaries and measure what is caught")
    s.add_argument("--patients", type=int, default=100)
    s.add_argument("--variants", type=int, default=3)
    s.add_argument("--out", default="results")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("demo", help="build the example files")
    s.add_argument("--out", default="examples")
    s.set_defaults(fn=cmd_demo)
    s = sub.add_parser("grade", help="check a summary with the rules AND an LLM grader (your API key)")
    s.add_argument("bundle")
    s.add_argument("summary")
    s.add_argument("--provider", choices=["anthropic", "gemini"], default="anthropic")
    s.add_argument("--model", required=True)
    s.add_argument("--html")
    s.add_argument("--cache", help="JSONL file to cache grader responses in")
    s.set_defaults(fn=cmd_grade)
    s = sub.add_parser("grade-eval", help="measure the LLM grader and the rules on labelled summaries")
    s.add_argument("--provider", choices=["anthropic", "gemini"], default="anthropic")
    s.add_argument("--model", required=True, help="grader model")
    s.add_argument("--writer-model", help="model that writes the summaries for human review (default: --model)")
    s.add_argument("--patients", type=int, default=25)
    s.add_argument("--review", type=int, default=10, help="LLM-written summaries to export for a clinician")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--out", default="results")
    s.add_argument("--dry-run", action="store_true", help="exercise the pipeline without calling the API")
    s.set_defaults(fn=cmd_grade_eval)
    s = sub.add_parser("agreement", help="score both checkers against a clinician's labels")
    s.add_argument("review_set")
    s.add_argument("labels")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_agreement)
    a = p.parse_args(argv)
    if a.cmd == "summarize" and a.llm and not a.model:
        p.error("--llm needs --model")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
