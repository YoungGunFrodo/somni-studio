"""Facts as memories, and what to look up when Somni's own answer path does not know.

What the user tells it is saved by the model itself, with the memory_remember tool, inside the turn and its goal
check (tools/catalog.py). Until 2026-11-26 a word list here decided first ("call me", "my sister", "remember")
and the model only rewrote the sentence; when it fired the model lost the tool and the answer skipped the check,
so a correction depended on its wording. What stays here: the Fact a memory is made from, and the lookup for the
local engine's "not sure" (fallback_call; a server's turn always goes through the tools).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

QUESTION = re.compile(r"^\s*(is|are|was|were|does|do|did|has|have|had|can|could|would|will|should|what|what'?s|whats|"
                      r"which|how|how'?s|who|who'?s|whos|when|where|where'?s|why|tell me|check)\b", re.I)
MAX_FACT_CHARS = 300                 # a memory made from an answer, at most
FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'd|me|my|mine|myself)\b", re.I)


@dataclass(frozen=True)
class Fact:
    topic: str
    sentence: str
    personal: bool = False               # said about the user ("remember that I want you to call me sir")

    @property
    def about_user(self) -> bool:
        return self.personal or self.sentence.lower().startswith(("the user", "the assistant should"))


def is_question(text: str) -> bool:
    t = text.strip()
    return t.endswith("?") or bool(QUESTION.match(t))


def slug(text: str, limit: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit].strip("-") or "note"


WEATHER = re.compile(r"\b(weather|forecast|rain\w*|snow\w*|sunny|cloudy|temperature outside|how (hot|cold|warm) "
                     r"is it|umbrella|jacket|coat|storm\w*|wind(y)?)\b", re.I)
LIVES_IN = re.compile(r"\b(?:lives|live|living|is based|located|resides) in ([a-z][\w .'-]*(?:, ?[a-z][\w .'-]*)?)",
                      re.I)
PLACE_IN_QUESTION = re.compile(r"\b(?:in|at|for|near) ((?!the\b|my\b|this\b|tomorrow\b|today\b)[a-z][\w.'-]*"
                               r"(?: [a-z][\w.'-]*)?(?:, ?[a-z][\w .'-]*)?)", re.I)
WHEN_WORDS = {"today", "tomorrow", "tonight", "morning", "afternoon", "evening", "weekend", "now"}


def weather_call(question: str) -> dict | None:
    """A weather question goes straight to the weather tool: measured, a 4B model asked "will it rain
    tomorrow in Chicago?" searched Wikipedia three times instead (85 s, no answer)."""
    if not WEATHER.search(question):
        return None
    found = PLACE_IN_QUESTION.search(question)
    words = found.group(1).rstrip("?.!").split() if found else []
    place = " ".join(w for w in words if w.lower().strip(",") not in WHEN_WORDS).strip(" ,")
    return {"name": "weather", "arguments": {"place": place}} if place else None


def fallback_call(question: str) -> dict | None:
    """When Somni says it is not sure: the tool call that can answer, or None (a question about the
    user, a statement, small talk: the web cannot know what the user's dog is called)."""
    if WEATHER.search(question):
        return weather_call(question) or {"name": "weather", "arguments": {}}
    if not is_question(question) or FIRST_PERSON.search(question) or len(question.split()) < 3:
        return None
    return {"name": "web_search", "arguments": {"query": question.strip().rstrip("?")}}


def home_place(summaries: list[str]) -> str:
    """'The user lives in Denver, Colorado.' -> 'Denver, Colorado'."""
    for text in summaries:
        found = LIVES_IN.search(text)
        if found:
            return found.group(1).strip().rstrip(".")
    return ""


def first_sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])[:MAX_FACT_CHARS]
