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
    a = p.parse_args(argv)
    if a.cmd == "summarize" and a.llm and not a.model:
        p.error("--llm needs --model")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
