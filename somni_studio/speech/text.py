"""Turning a streamed answer into speakable sentences."""
from __future__ import annotations

import re

CITATION = re.compile(r"\[(?:memory:\s*)?[^\]\s]*[/:][^\]]*\]", re.I)    # [memory: key] or a bare [subject/attr]
MARKDOWN = re.compile(r"[*_`#>|]+")
SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n{2,}")
MAX_CHUNK = 260          # a clause this long is spoken without waiting for its full stop
MIN_CHUNK = 12           # very short fragments wait to be joined with the next sentence


def speakable(text: str) -> str:
    """What should be read aloud: no citations, no markdown symbols, tidy whitespace."""
    text = CITATION.sub("", text)
    text = MARKDOWN.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Leftovers from a rewritten stream in front of a sentence (measured 2026-11-23: ".1Ah, I see" was spoken
    # for "Ah, I see"): stray punctuation and digits stuck to a capital letter are not read out.
    return re.sub(r"^[.,;:)\]\-\d]+(?=[A-Z])", "", text)


class SentenceSplitter:
    """Feed it the answer as it streams; it returns sentences as soon as they are complete.

    Tokens normally extend the text. A provider may also replace the whole text (a server that is
    not streamed, or a tokenizer merge); then only what was not spoken yet is used.
    """

    def __init__(self) -> None:
        self._text = ""
        self._spoken = 0           # characters of self._text already turned into sentences

    def feed(self, piece: str, replace: bool = False) -> list[str]:
        if replace:
            if not piece.startswith(self._text[: self._spoken]):
                # Something already said changed (a tokenizer merge, a curly apostrophe or dash). The change is
                # in the spoken part, so the unspoken rest keeps its place, shifted by the change in length.
                # (It used to mark the whole new text as said, so the sentence in progress was never spoken:
                # measured 2026-11-23, the last sentence of a long answer went missing.)
                self._spoken = _map_position(self._text, piece, self._spoken) if self._spoken else 0
            self._text = piece
        else:
            self._text += piece
        return self._take(final=False)

    def finish(self, final_text: str | None = None) -> list[str]:
        out = []
        if final_text is not None and final_text != self._text:
            out += self.feed(final_text, replace=True)
        return out + self._take(final=True)

    def _take(self, final: bool) -> list[str]:
        out = []
        while True:
            rest = self._text[self._spoken:]
            match = SENTENCE_END.search(rest)
            first = self._first_clause(rest, match.end() if match else (len(rest) if final else 0))
            if first:
                end = first
            elif match:
                end = match.end()
            elif len(rest) > MAX_CHUNK:
                cut = max(rest.rfind(", ", 0, MAX_CHUNK), rest.rfind("; ", 0, MAX_CHUNK))
                end = cut + 2 if cut > MIN_CHUNK else MAX_CHUNK
            elif final and rest.strip():
                end = len(rest)
            else:
                break
            chunk = speakable(rest[:end])
            if len(chunk) < MIN_CHUNK and not final and match and end < len(rest):
                # too short on its own ("Yes."): join it with the next sentence
                nxt = SENTENCE_END.search(rest, end)
                if nxt is None:
                    break
                end = nxt.end()
                chunk = speakable(rest[:end])
            self._spoken += end
            if chunk:
                out.append(chunk)
        return out

    def _first_clause(self, rest: str, limit: int) -> int:
        """Where the first thing said may end early: at a clause break inside the first sentence.

        The voice waits for a chunk to be synthesised before it speaks, and that time grows with its
        length (measured 2026-11-28, Kokoro on the CPU: 0.56 s for "The office lights are now on," and
        1.29 s for the whole 15-word sentence), so the first clause is spoken while the rest is made.
        Both halves must be worth saying on their own ("Good evening, sir." stays whole).
        """
        if self._spoken or not limit:
            return 0
        sentence = rest[:limit]
        for m in re.finditer(r"[,;:] ", sentence):
            head, tail = speakable(sentence[: m.end()]), speakable(sentence[m.end():])
            if len(head) >= MIN_CHUNK and len(tail) >= 2 * MIN_CHUNK:
                return m.end()
        return 0


def _map_position(old: str, new: str, pos: int) -> int:
    """Where position `pos` of `old` is in `new`, after small edits (difflib's matching blocks)."""
    import difflib
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if i1 <= pos <= i2:
            if tag == "equal":
                return j1 + (pos - i1)
            return j2 if pos == i2 else j1 + min(pos - i1, j2 - j1)
    return min(len(new), pos)
