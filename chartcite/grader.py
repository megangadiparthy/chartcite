"""An LLM grader: a second, independent check of every sentence in a summary.

The rule verifier (verify.py) is precise about numbers, dates, terms and trend
words, but it cannot read meaning: an unsupported judgement ("control is
excellent") or a wrong reason for stopping a drug passes it. An LLM grader can
read meaning, but it can also be wrong in ways that are hard to predict. So
ChartCite runs both and measures each against labelled data (grader_eval.py).

The grader sees the full fact table and the summary split into numbered
sentences (with the same splitter the rule verifier uses, so verdicts line up
sentence by sentence) and must answer in JSON:

    {"sentences": [{"n": 1, "supported": true, "category": "none", "reason": ""}],
     "not_mentioned": ["F12"]}

Responses are cached on disk keyed by a hash of (model, prompt), so a rerun is
free and every reported number can be re-derived from the saved responses
without an API key.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .facts import Fact, fact_table
from .verify import Issue, Report, split_sentences

CATEGORIES = ["none", "wrong_value", "wrong_unit", "wrong_date", "wrong_drug_or_diagnosis", "wrong_name",
              "wrong_status", "wrong_direction", "wrong_reason", "unsupported_claim", "citation_error"]

PROMPT = """You are auditing a clinical summary against the patient's record. A clinician will rely on this summary, so any statement the record does not support is an error.

RECORD (each fact has an ID):
{facts}

SUMMARY SENTENCES (each ends with the IDs of the facts it relies on):
{sentences}

For EACH sentence, decide whether everything it states is supported by the record.
- Check every number, unit, date, drug, diagnosis, name, medication status (current, stopped, started), direction of change (rose, fell, improved, stable) and any stated reason.
- The cited facts must support the sentence. A sentence with no citation, or whose citations do not include the facts that support it, is a citation_error even if the statement is true elsewhere in the record.
- Rounding to the precision written is fine (7.9 for 7.94). Paraphrase is fine. Leaving details out is fine.
- Clinical judgement, advice or interpretation that the record does not state (for example "control is excellent") is an unsupported_claim.
- Check statements like "no allergies are recorded" against the whole record.

Then list the IDs of any allergies, active medications and active diagnoses that the summary never mentions.

Reply with JSON only, no other text:
{{"sentences": [{{"n": 1, "supported": true, "category": "none", "reason": ""}}], "not_mentioned": []}}

"category" is one of: {categories}.
"reason" is empty when supported; otherwise under 25 words, quoting the fact that conflicts."""


def build_prompt(sentences: list[str], facts: list[Fact]) -> str:
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    return PROMPT.format(facts=fact_table(facts), sentences=numbered, categories=", ".join(CATEGORIES))


@dataclass
class Verdict:
    n: int
    text: str
    supported: bool | None            # None: the grader did not return a verdict for this sentence
    category: str = "none"
    reason: str = ""


@dataclass
class GraderReport:
    sentences: list[Verdict]
    not_mentioned: list[str] = field(default_factory=list)
    error: str | None = None          # set when the response could not be parsed

    @property
    def flagged(self) -> list[Verdict]:
        return [v for v in self.sentences if v.supported is False]

    def to_dict(self) -> dict:
        return {"sentences": [v.__dict__ for v in self.sentences], "not_mentioned": self.not_mentioned,
                "error": self.error}


class Cache:
    """Append-only JSONL cache of raw responses: {"key", "model", "response"} per line."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._data[row["key"]] = row["response"]

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:24]

    def get(self, model: str, prompt: str) -> str | None:
        return self._data.get(self.key(model, prompt))

    def put(self, model: str, prompt: str, response: str) -> None:
        k = self.key(model, prompt)
        with self._lock:
            self._data[k] = response
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": k, "model": model, "response": response}) + "\n")

    def __len__(self) -> int:
        return len(self._data)


Complete = Callable[[str], str]      # prompt -> response text


def api_complete(provider: str, model: str, max_tokens: int = 1500, retries: int = 6) -> Complete:
    """A prompt->text function for a hosted model, with backoff on rate limits and overloads."""
    from .llm import complete

    def call(prompt: str) -> str:
        for attempt in range(retries):
            try:
                return complete(prompt, provider=provider, model=model, max_tokens=max_tokens)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                    time.sleep(min(60, 2 ** attempt + random.random()))
                    continue
                body = e.read().decode(errors="replace")[:300]
                raise RuntimeError(f"{provider} API error {e.code}: {body}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise RuntimeError("unreachable")
    return call


def parse(response: str, sentences: list[str]) -> GraderReport:
    text = response.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
        rows = {int(r["n"]): r for r in data.get("sentences", []) if "n" in r}
        out = []
        for i, s in enumerate(sentences, start=1):
            r = rows.get(i)
            if r is None:
                out.append(Verdict(i, s, None))
                continue
            sup = r.get("supported")
            sup = sup if isinstance(sup, bool) else str(sup).lower() == "true"
            cat = r.get("category", "none") or "none"
            out.append(Verdict(i, s, sup, cat if cat in CATEGORIES else "unsupported_claim", r.get("reason", "") or ""))
        nm = [str(x).strip("[] ") for x in data.get("not_mentioned", []) if str(x).strip()]
        return GraderReport(out, nm)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return GraderReport([Verdict(i, s, None) for i, s in enumerate(sentences, start=1)], [],
                            error=f"unparseable response ({type(e).__name__})")


def grade(summary: str, facts: list[Fact], complete: Complete, model: str = "model",
          cache: Cache | None = None) -> GraderReport:
    sentences = split_sentences(summary)
    prompt = build_prompt(sentences, facts)
    response = cache.get(model, prompt) if cache is not None else None
    if response is None:
        response = complete(prompt)
        rep = parse(response, sentences)
        if cache is not None and rep.error is None:      # never cache a broken response
            cache.put(model, prompt, response)
        return rep
    return parse(response, sentences)


def combine(rules: Report, llm: GraderReport) -> Report:
    """Rules + LLM: a sentence is flagged if either checker flags it (issues from both are kept)."""
    out = []
    for s, v in zip(rules.sentences, llm.sentences):
        issues = list(s.issues)
        if v.supported is False:
            issues.append(Issue(f"llm:{v.category}", f"LLM grader: {v.reason or v.category}"))
        out.append(type(s)(text=s.text, citations=s.citations, issues=issues))
    return Report(sentences=out, missing=rules.missing)
