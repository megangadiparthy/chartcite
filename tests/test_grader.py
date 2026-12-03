"""LLM grader: parsing, caching, alignment and scoring, all without network access."""

import json

from chartcite.cli import main
from chartcite.grader import Cache, build_prompt, combine, grade, parse
from chartcite.grader_eval import (agreement, build_trials, cohen_kappa, patient_facts, run_trials, score,
                                   wilson)
from chartcite.inject import BLIND_SPOTS, INJECTORS
from chartcite.verify import split_sentences, verify


def _answer(sentences, bad=(), missing=()):
    return json.dumps({"sentences": [{"n": i + 1, "supported": (i not in bad),
                                      "category": "none" if i not in bad else "wrong_value",
                                      "reason": "" if i not in bad else "conflicts with record"}
                                     for i in range(len(sentences))],
                       "not_mentioned": list(missing)})


def test_parse_handles_fences_gaps_and_garbage():
    sents = ["A [F1].", "B [F2].", "C [F3]."]
    fenced = "```json\n" + json.dumps({"sentences": [{"n": 1, "supported": True, "category": "none"},
                                                     {"n": 3, "supported": "false", "category": "made_up",
                                                      "reason": "x"}],
                                       "not_mentioned": ["[F9]"]}) + "\n```"
    rep = parse(fenced, sents)
    assert [v.supported for v in rep.sentences] == [True, None, False]
    assert rep.sentences[2].category == "unsupported_claim"       # unknown categories are normalised
    assert rep.not_mentioned == ["F9"]
    bad = parse("I think it's fine.", sents)
    assert bad.error and all(v.supported is None for v in bad.sentences)


def test_grade_aligns_with_rule_sentences_and_caches(tmp_path):
    facts = patient_facts(5000)
    trials = [t for t in build_trials(1) if t.kind == "Changed number"]
    t = trials[0]
    sents = split_sentences(t.summary)
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return _answer(sents, bad={t.broken})

    cache = Cache(tmp_path / "c.jsonl")
    rep = grade(t.summary, facts, fake, "m", cache)
    assert len(rep.sentences) == len(verify(t.summary, facts).sentences)
    assert [v.n for v in rep.flagged] == [t.broken + 1]
    grade(t.summary, facts, fake, "m", Cache(tmp_path / "c.jsonl"))   # reloaded from disk
    assert len(calls) == 1
    assert "Reply with JSON only" in build_prompt(sents, facts)


def test_unparseable_responses_are_not_cached(tmp_path):
    facts = patient_facts(5000)
    t = build_trials(1)[0]
    cache = Cache(tmp_path / "c.jsonl")
    rep = grade(t.summary, facts, lambda p: "not json", "m", cache)
    assert rep.error and len(cache) == 0


def test_combine_keeps_issues_from_both():
    facts = patient_facts(5000)
    t = next(x for x in build_trials(1) if x.kind == "Unsupported judgement")
    rules = verify(t.summary, facts)
    assert rules.sentences[t.broken].ok                          # the rules can't see it...
    llm = parse(_answer(split_sentences(t.summary), bad={t.broken}), split_sentences(t.summary))
    both = combine(rules, llm)
    assert not both.sentences[t.broken].ok                       # ...the combined check can
    assert both.sentences[t.broken].issues[0].kind.startswith("llm:")


def test_trials_cover_every_error_type_and_omissions_know_what_went_missing():
    trials = build_trials(6)
    kinds = {t.kind for t in trials}
    assert {"clean", *INJECTORS, *BLIND_SPOTS} <= kinds
    om = [t for t in trials if t.broken == -1]
    assert om and all(t.expected_missing for t in om)
    assert min(t.patient for t in trials) == 5000                 # held out from the rules' dev seeds


def test_score_perfect_and_blind_graders():
    trials = build_trials(3)
    answers = {}
    for t in trials:
        sents = split_sentences(t.summary)
        bad = {t.broken} if t.broken is not None and t.broken >= 0 else set()
        answers[build_prompt(sents, patient_facts(t.patient))] = _answer(sents, bad, t.expected_missing)
    perfect = score(run_trials(trials, answers.__getitem__, "oracle", workers=2))
    assert all(r["llm"] == 1.0 for r in perfect["table"])
    assert perfect["clean"]["llm_false_flags"] == 0
    assert perfect["sentence_level"]["llm"]["recall"] == 1.0
    lazy = score(run_trials(trials, lambda p: '{"sentences": [], "not_mentioned": []}', "lazy", workers=2))
    assert all(r["llm"] == 0.0 for r in lazy["table"])
    assert lazy["clean"]["unanswered"] > 0


def test_agreement_and_statistics():
    review = [{"patient_seed": 1, "sentences": [
        {"n": 1, "rules_ok": True, "llm_supported": True},
        {"n": 2, "rules_ok": False, "llm_supported": False},
        {"n": 3, "rules_ok": True, "llm_supported": False}]}]
    labels = [{"patient_seed": 1, "n": 1, "label": "right"}, {"patient_seed": 1, "n": 2, "label": "wrong"},
              {"patient_seed": 1, "n": 3, "label": "wrong"}]
    res = agreement(review, labels)
    assert res["labelled_sentences"] == 3 and res["marked_wrong"] == 2
    assert res["llm"]["recall"] == 1.0 and res["rules"]["recall"] == 0.5
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    lo, hi = wilson(18, 20)
    assert lo < 0.9 < hi


def test_cli_dry_run(capsys):
    assert main(["grade-eval", "--model", "fake", "--patients", "1", "--review", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "Planted error" in out
