"""Look-up memories: lists and how-tos are looked up at wake, not recited from the weights.

Somni Studio finding (2026-11-22): a 4B model failed exact recall of long memories (the user's
device list, how to add a device, how to set the lights in a room), and nobody needs those
paragraphs word for word in the weights: wake reads memory before every answer. What matters is
that the model FINDS them and USES them correctly. So, for a look-up memory (user-approved
2026-11-22):

- consolidation trains only lookup practice (the question with what wake's recall returns for it,
  answered the way the base model reads it); no bare recall, and dreaming skips it,
- every gate probes it the same way, with the recall context, and grades it by coverage
  (`answers_cover`): the answer must contain the memory's distinctive words, not the paragraph
  verbatim.

Short facts (names, codes, places) stay ordinary memories: recalled from the weights, graded
exactly. The toy brain's memories are all short, so the self-test is unchanged.

Also here: grading for memories whose value is a whole sentence ("The user's preferred name is
sir."). A plain question ("What should you call me?") is answered "Sir.", which exact matching of
the sentence fails. Coverage asks for the sentence's distinctive words ("sir") instead.
"""
from __future__ import annotations

import math
import re

# Words that carry no answer: function words and the two parties of every home conversation.
STOPWORDS = set("""a an the and or nor but of to in on at by for with from as into onto about is are
was were be been being am it its this that these those there their they them then than so not no
yes what which who whom whose when where why how do does did done can could should would will shall
may might must you your yours i my me mine we our us he she his her him user users somni
""".split())

LONG_VALUE = 120          # characters: a value longer than this is a look-up memory
LIST_SEPARATORS = 4       # commas + semicolons: a value with this many is a list
SENTENCE_WORDS = 5        # words: a value this long is graded by coverage


def is_lookup(memory) -> bool:
    """Lists and how-tos (looked up at wake), as opposed to short facts (recalled)."""
    value = str(getattr(memory, "value", "") or "")
    key = f"/{str(getattr(memory, 'key', '')).lower()}/"
    return (getattr(memory, "type", "") in ("skill", "procedure", "list")
            or "/how-to/" in key or key.startswith("/how/")
            or len(value) > LONG_VALUE or value.count(",") + value.count(";") >= LIST_SEPARATORS)


def graded_by_coverage(memory) -> bool:
    return is_lookup(memory) or len(str(getattr(memory, "value", "")).split()) >= SENTENCE_WORDS


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _same(a: str, b: str) -> bool:
    """One word, allowing a suffix: name ~ named, light ~ lights, live ~ lives."""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 4 and long_.startswith(short) and len(long_) - len(short) <= 3


def answer_terms(expected: str, exclude: str = "") -> tuple[list[str], list[str]]:
    """(terms, must): the words that carry an answer, without function words or words already in
    `exclude` (the question, the memory's key). `must` are the ones no answer may miss: names
    (capitalised, not first word), anything with a digit, tool names (home_control)."""
    ex = _words(exclude)
    terms = []
    for w in _words(expected):
        if (w in STOPWORDS or (len(w) < 3 and not any(c.isdigit() for c in w))
                or any(_same(w, e) for e in ex) or w in terms):
            continue
        terms.append(w)
    must = []
    for i, tok in enumerate(re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.]*[A-Za-z0-9_]|[A-Za-z0-9]", str(expected))):
        tok = tok.strip(".")
        special = "_" in tok or any(c.isdigit() for c in tok) or (i > 0 and tok[:1].isupper())
        low = tok.lower()
        if special and low not in STOPWORDS and not any(_same(low, e) for e in ex) and low not in must:
            must.append(low)
    return terms, must


def answers_cover(predicted: str, expected: str, exclude: str = "", share: float = 0.6) -> bool:
    """Coverage grading: the exact value, or its distinctive words (every name, number and tool
    name, 90% of them in a long list; and `share` of all distinctive words)."""
    from .models.base import answers_match
    if answers_match(predicted, expected):
        return True
    terms, must = answer_terms(expected, exclude)
    if not terms and not must:
        return False                       # nothing distinctive: only the exact value counts
    text = str(predicted).lower()
    got = _words(text)
    have = lambda t: any(_same(t, g) for g in got)
    found_must = sum(1 for t in must if t in text or all(have(p) for p in _words(t)))
    if found_must < (len(must) if len(must) <= 5 else math.ceil(0.9 * len(must))):
        return False
    parts = {w for t in must for w in _words(t)}
    terms = [t for t in terms if t not in parts]        # counted once, as the name they belong to
    if len(terms) > 8 or len(str(expected)) > LONG_VALUE:
        # A how-to lists alternatives ("the genre or station", "pause or stop"): a correct answer
        # names some of them. Its names and tool names (must) are already all checked above.
        share = min(share, 0.4)
    return not terms or sum(map(have, terms)) >= math.ceil(share * len(terms))


def gives_away(question: str, value: str, key: str = "") -> bool:
    """A question that contains the answer of a sentence or a long value: any name, number or
    tool name of the answer, or half of its distinctive words. Words of the memory's key do not
    count (a question about "the user's friend" may say "friend")."""
    terms, must = answer_terms(value, key)
    q = str(question).lower()
    qw = _words(q)
    if any(t in q for t in must):
        return True
    hits = sum(1 for t in terms if any(_same(t, w) for w in qw))
    return bool(terms) and hits >= max(1, math.ceil(0.5 * len(terms)))


def recall_left(question: str, value: str, key: str = "") -> bool:
    """Training data: does the question leave part of the answer to recall? A memory with several details ("The
    user's dog Losa is 5 years old and is scared of mirrors") is naturally asked about one detail by naming another
    ("How old is the user's dog Losa?"): that still teaches the age and the fear. Only a question that gives away
    everything the answer holds (every name and number, and half its other distinctive words) teaches copying.
    `gives_away` (any name or number in the question) stays the probes' rule; applied to training it dropped 5 of 6
    pairs of every multi-detail memory and those memories were never learned (proof run, 2026-12-07: 0% over six
    nights)."""
    terms, must = answer_terms(value, key)
    q = str(question).lower()
    if any(t not in q for t in must):
        return True
    parts = {w for t in must for w in _words(t)}
    rest = [t for t in terms if t not in parts]
    qw = _words(q)
    missing = sum(1 for t in rest if not any(_same(t, w) for w in qw))
    return bool(rest) and missing >= max(1, math.ceil(0.5 * len(rest)))


def context_rows(store, question: str) -> list[dict]:
    """What wake's recall returns for a question, in the probe's stored-context form."""
    from .wake.orchestrator import Orchestrator
    return [{"key": c.key, "summary": c.summary, "id": c.id}
            for c in Orchestrator(store, None).recall(question)]
