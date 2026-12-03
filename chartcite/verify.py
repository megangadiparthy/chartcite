"""Check every sentence of a summary against the facts it cites.

A sentence passes only if everything checkable in it is backed by a cited fact:

  citations   at least one, and every cited ID exists
  numbers     each number appears in a cited fact (at the precision written),
              and in a fact about the lab/drug it is written next to
  dates       each date matches a cited fact's date (day, month or year precision)
  units       each unit appears in a cited fact
  terms       each drug, diagnosis, lab or allergen named is in a cited fact
  status      "stopped" / "current" / "started" agree with the medication record
  direction   "fell", "rose", "improved", "stable" agree with the cited results
  negatives   "no allergies" is checked against the whole record

It also reports coverage: allergies, active medications and active conditions
in the record that the summary never mentions. Precision without coverage
would reward a summary that says almost nothing.

The checks are rules, not a model. They catch wrong numbers, dates, drugs,
units, trends and statuses. They cannot judge clinical interpretation
("well controlled"), and terms outside vocab.py are not checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .facts import Fact
from .vocab import HIGHER_IS_BETTER, LOWER_IS_BETTER, find_terms, find_units

CITE = re.compile(r"\[([FT]\d+)\]")
_MON = (r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
        r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
DATE_PATTERNS = [
    ("iso", "day", re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")),
    ("mdy", "day", re.compile(rf"\b{_MON}\s+(?P<d>\d{{1,2}}),?\s+(?P<y>\d{{4}})\b")),
    ("dmy", "day", re.compile(rf"\b(?P<d>\d{{1,2}})\s+{_MON}\s+(?P<y>\d{{4}})\b")),
    ("my", "month", re.compile(rf"\b{_MON}\s+(?P<y>\d{{4}})\b")),
    ("m/y", "month", re.compile(r"\b(?P<m>\d{1,2})/(?P<y>\d{4})\b")),
    ("y", "year", re.compile(r"\b(?P<y>19\d{2}|20\d{2})\b")),
]
MONTH_NUM = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                                             "oct", "nov", "dec"])}
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")

STOP_CUES = re.compile(r"\b(stopped|discontinued|no longer|taken off|switched from|ceased|was stopped)\b", re.I)
ACTIVE_CUES = re.compile(r"\b(currently|current|active|continues|remains on|is on|takes|taking)\b", re.I)
START_CUES = re.compile(r"\b(started|initiated|began|begun|commenced)\b", re.I)
DOWN = re.compile(r"\b(fell|fallen|dropped|decreased|declined|came down|went down|lowered|reduced|down from)\b", re.I)
UP = re.compile(r"\b(rose|risen|increased|climbed|went up|up from)\b", re.I)
BETTER = re.compile(r"\b(improved|improving|improvement)\b", re.I)
WORSE = re.compile(r"\b(worsened|worsening|deteriorated)\b", re.I)
FLAT = re.compile(r"\b(stable|unchanged|steady)\b", re.I)
NO_ALLERGY = re.compile(r"\b(no (known )?(drug )?allerg|nkda\b|no allergies)", re.I)
LABELS = {"lab:a1c": "HbA1c", "lab:ldl": "LDL", "lab:hdl": "HDL", "lab:egfr": "eGFR", "vital:bp": "blood pressure",
          "vital:bmi": "BMI", "vital:weight": "weight", "lab:creatinine": "creatinine", "lab:glucose": "glucose",
          "lab:trig": "triglycerides", "lab:chol": "total cholesterol"}
ABBREV = ["Mr.", "Ms.", "Mrs.", "Dr.", "e.g.", "i.e.", "vs.", "approx."]
RATIO = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b")
FROM_TO = re.compile(r"\bfrom\s+(\d+(?:\.\d+)?)[^\d]{0,40}?\bto\s+(\d+(?:\.\d+)?)")
NAME = re.compile(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b")
TITLE_NAME = re.compile(r"\b(?:Mr|Ms|Mrs|Mx)\.?\s+([A-Z][a-z]+)\b")
NOT_NAMES = {"She", "He", "The", "This", "Patient", "Current", "Active", "Most", "Latest", "Last", "No",
             "Medications", "Allergies", "Weight", "Her", "His", "In", "On", "Since", "Overall", "Today"}


@dataclass
class Issue:
    kind: str
    detail: str


@dataclass
class SentenceCheck:
    text: str
    citations: list[str]
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass
class Report:
    sentences: list[SentenceCheck]
    missing: list[Fact]               # must-mention facts never mentioned

    @property
    def flagged(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if not s.ok]

    def to_dict(self) -> dict:
        return {
            "sentences": [{"text": s.text, "citations": s.citations, "ok": s.ok,
                           "issues": [{"kind": i.kind, "detail": i.detail} for i in s.issues]}
                          for s in self.sentences],
            "missing": [f.to_dict() for f in self.missing],
        }


# --- parsing ------------------------------------------------------------------

def normalize(text: str) -> str:
    t = re.sub(r"\[\s*((?:[FT]\d+)(?:\s*[,;]\s*[FT]\d+)+)\s*\]",
               lambda m: "".join(f"[{x.strip()}]" for x in re.split(r"[,;]", m.group(1))), text)
    # citations placed after the full stop belong to that sentence
    t = re.sub(r"\.\s*((?:\[[FT]\d+\]\s*)+)(?=\s|$)", lambda m: " " + m.group(1).replace(" ", "") + ".", t)
    t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()


def split_sentences(text: str) -> list[str]:
    t = normalize(text)
    for a in ABBREV:
        t = t.replace(a, a.replace(".", "\x00"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", t)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


def find_dates(text: str) -> list[tuple[int, int, date, str, str]]:
    """(start, end, date, precision, style); earlier patterns win overlaps."""
    taken = [False] * len(text)
    found = []
    for style, precision, pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            g = m.groupdict()
            try:
                y = int(g["y"])
                mo = int(g["m"]) if g.get("m") else MONTH_NUM[g["mon"][:3].lower()] if g.get("mon") else 1
                d = int(g["d"]) if g.get("d") else 1
                when = date(y, mo, d)
            except (ValueError, KeyError):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            found.append((m.start(), m.end(), when, precision, style))
    return sorted(found)


def _mask(text: str, spans) -> str:
    chars = list(text)
    for s, e, *_ in spans:
        for i in range(s, e):
            chars[i] = " "
    return "".join(chars)


def find_numbers(text: str) -> list[tuple[int, int, float, int]]:
    """Numbers outside citations, dates, units and clinical terms: (start, end, value, decimals)."""
    body = CITE.sub(lambda m: " " * len(m.group(0)), text)
    body = _mask(body, find_dates(body))
    body = _mask(body, find_units(body))
    body = _mask(body, find_terms(body))
    out = []
    for m in NUMBER.finditer(body):
        s = m.group(0)
        out.append((m.start(), m.end(), float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


# --- checks -------------------------------------------------------------------

def _num_in(x: float, dec: int, facts) -> bool:
    return any(abs(round(n, dec) - x) < 1e-9 for f in facts for n in f.numbers)


def _date_in(d: date, precision: str, facts) -> bool:
    for f in facts:
        for fd in f.dates:
            if fd.year != d.year:
                continue
            if precision == "year" or (fd.month == d.month and (precision == "month" or fd.day == d.day)):
                return True
    return False


def check_sentence(text: str, by_id: dict[str, Fact], record: list[Fact]) -> SentenceCheck:
    cites = CITE.findall(text)
    sc = SentenceCheck(text=text, citations=cites)
    add = lambda k, d: sc.issues.append(Issue(k, d))  # noqa: E731
    body = CITE.sub(lambda m: " " * len(m.group(0)), text)

    if not cites:
        add("uncited", "No citation for this sentence.")
    for c in cites:
        if c not in by_id:
            add("bad_citation", f"[{c}] does not exist in the record.")
    cited = [by_id[c] for c in cites if c in by_id]
    cited_concepts = set().union(*(f.concepts for f in cited)) if cited else set()

    if NO_ALLERGY.search(body):
        allergies = [f for f in record if f.kind == "allergy"]
        if allergies:
            add("contradicts_record", "Says no allergies, but the record lists: "
                + "; ".join(f.value for f in allergies) + ".")

    dates = find_dates(body)
    terms = find_terms(_mask(body, dates))
    for s, e, surface, concepts in terms:
        if not set(concepts) & cited_concepts:
            add("term", f"'{surface}' is not in the cited facts.")

    # dates, bound to the nearest diagnosis/drug/lab written before them
    anchors = [(s, set(cs)) for s, e, _, cs in terms
               if any(c.startswith(("lab:", "vital:", "med:", "cond:", "allergen:")) for c in cs)]
    for s, e, d, precision, _ in dates:
        label = body[s:e]
        prior = [cs for ts, cs in anchors if ts < s]
        if prior:
            bound = [f for f in cited if f.concepts & prior[-1]]
            if bound and _date_in(d, precision, bound):
                continue
            if _date_in(d, precision, cited):
                add("date", f"Date '{label}' is in the cited facts but belongs to a different item.")
                continue
        elif _date_in(d, precision, cited):
            continue
        add("date", f"Date '{label}' is not in the cited facts.")

    units = find_units(_mask(body, dates))
    cited_units = set().union(*(f.units for f in cited)) if cited else set()
    for s, e, unit in units:
        if unit not in cited_units:
            add("unit", f"Unit '{unit}' does not match the cited facts.")

    # numbers, bound to the nearest lab/vital/drug written before them
    anchor_terms = [(s, concepts) for s, e, _, concepts in terms
                    if any(c.startswith(("lab:", "vital:", "med:")) for c in concepts)]
    for s, e, x, dec in find_numbers(text):
        prior = [cs for ts, cs in anchor_terms if ts < s]
        label = f"{x:.{dec}f}"
        if prior:
            near = set(prior[-1])
            bound = [f for f in cited if f.concepts & near]
            if bound and _num_in(x, dec, bound):
                continue
            if _num_in(x, dec, cited):
                add("number", f"{label} is in the cited facts but not for the item it is written next to.")
                continue
        elif _num_in(x, dec, cited):
            continue
        add("number", f"{label} is not in the cited facts.")

    # a value written with a date ("7.9% (Sep 2026)") must be that result on that date
    nums = find_numbers(text)
    for k, (s, e, x, dec) in enumerate(nums):
        nxt = nums[k + 1][0] if k + 1 < len(nums) else len(text)
        follow = [(ds, d, p) for ds, de, d, p, _ in dates
                  if e <= ds < min(nxt, e + 40) and "between" not in text[e:ds]]
        if not follow or not any(f.pairs for f in cited):
            continue
        _, d, p = follow[0]
        ok = any(abs(round(v, dec) - x) < 1e-9 and _date_in(d, p, [Fact(id="", kind="", text="", dates=[fd])])
                 for f in cited for v, fd in f.pairs)
        if not ok and _num_in(x, dec, cited):
            add("number", f"{x:.{dec}f} is a real result, but not the one from that date.")

    # "142/84" must be systolic/diastolic of one cited reading, in that order
    for m in RATIO.finditer(_mask(body, dates)):
        ratios = [r for f in cited for r in f.ratios]
        if ratios and (float(m.group(1)), float(m.group(2))) not in ratios:
            add("number", f"{m.group(0)} does not match a cited blood pressure reading.")

    # names: "Firstname Lastname" or "Ms. Lastname" must match the patient when one is cited
    pt = next((f for f in cited if f.kind == "patient"), None)
    if pt:
        masked = _mask(_mask(body, dates), terms)
        for m in NAME.finditer(masked):
            first, last = m.group(1), m.group(2)
            if first in NOT_NAMES:
                continue
            if (first, last) != (pt.value["given"], pt.value["family"]):
                add("name", f"'{first} {last}' is not the patient's name in the record.")
        for m in TITLE_NAME.finditer(masked):
            if m.group(1) != pt.value["family"]:
                add("name", f"'{m.group(0)}' is not the patient's name in the record.")

    # medication status
    med_concepts = {c for _, _, _, cs in terms for c in cs if c.startswith("med:")}
    med_facts = [f for f in cited if f.kind == "medication" and f.concepts & med_concepts]
    stop, active, start = STOP_CUES.search(body), ACTIVE_CUES.search(body), START_CUES.search(body)
    if med_facts:
        if stop and all(f.status == "active" for f in med_facts):
            add("status", "Says a medication was stopped, but the record shows it as active.")
        if active and not stop and any(f.status == "stopped" for f in med_facts):
            names = ", ".join(f.value["display"] for f in med_facts if f.status == "stopped")
            add("status", f"Describes as current a medication the record shows as stopped ({names}).")
        if start and not stop and dates:
            for f in med_facts:
                start_d = f.dates[0]
                if not any(_date_in(d, p, [Fact(id="", kind="", text="", dates=[start_d])])
                           for _, _, d, p, _ in dates):
                    add("status", f"Says '{f.value['display']}' was started on a date that is not its start date.")

    # trend direction, judged per lab/vital: each one owns the text from where it
    # is named up to the next one ("LDL fell ..., while HDL rose ...")
    masked = _mask(body, dates)
    labs = [(s, [c for c in cs if c.startswith(("lab:", "vital:"))]) for s, _, _, cs in terms]
    labs = [(s, cs) for s, cs in labs if cs]
    for k, (s, cs) in enumerate(labs):
        concept = cs[0]
        seg = masked[(0 if k == 0 else s):(labs[k + 1][0] if k + 1 < len(labs) else len(masked))]
        claim = _claim(seg, concept)
        if claim is None:
            continue
        trend = [f for f in cited if f.kind == "trend" and concept in f.concepts]
        obs = sorted((f for f in cited if f.kind == "observation" and concept in f.concepts), key=lambda f: f.when)
        actual = None
        if trend:
            actual = trend[0].direction
        elif len(obs) >= 2:
            change = obs[-1].value - obs[0].value
            actual = "flat" if abs(change) < 1e-9 else ("up" if change > 0 else "down")
        name = LABELS.get(concept, concept.split(":")[1])
        if actual is None:
            add("direction", f"Describes a change in {name}, but cites only a single result.")
        elif actual != claim:
            add("direction", f"Says {name} went {claim}; the cited results went {actual}.")
        m = FROM_TO.search(seg)
        if m and claim in ("up", "down"):
            a, b = float(m.group(1)), float(m.group(2))
            if (claim == "down" and b > a) or (claim == "up" and b < a):
                add("direction", f"Says {name} went {claim}, but {m.group(1)} → {m.group(2)} goes the other way.")
    return sc


def _claim(seg: str, concept: str) -> str | None:
    if DOWN.search(seg):
        return "down"
    if UP.search(seg):
        return "up"
    if BETTER.search(seg):
        return "up" if concept in HIGHER_IS_BETTER else "down"
    if WORSE.search(seg):
        return "down" if concept in HIGHER_IS_BETTER else "up"
    if FLAT.search(seg):
        return "flat"
    return None


def must_mention(record: list[Fact]) -> list[Fact]:
    return [f for f in record if f.kind == "allergy"
            or (f.kind == "medication" and f.status == "active")
            or (f.kind == "condition" and f.status == "active")]


def verify(summary: str, facts: list[Fact]) -> Report:
    by_id = {f.id: f for f in facts}
    sentences = [check_sentence(s, by_id, facts) for s in split_sentences(summary)]
    mentioned: set[str] = set()
    for s in sentences:
        for _, _, _, cs in find_terms(s.text):
            mentioned.update(cs)
    missing = [f for f in must_mention(facts) if not (f.concepts & mentioned)]
    return Report(sentences=sentences, missing=missing)
