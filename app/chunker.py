"""Recursive paragraph and sentence chunker.

Text is split on blank lines into paragraphs, long paragraphs are split on
sentence boundaries, and anything still oversized is hard wrapped at a word
boundary. Paragraphs are then packed into chunks of roughly ``chunk_size``
characters. A tail of ``chunk_overlap`` characters is carried into the next
chunk so a sentence that straddles a boundary stays readable in both.

Every chunk keeps the section label that was active where the chunk starts.
Labels come from markdown headings, numbered headings such as
"Section 4. Bid Security", addendum titles, and page markers such as
"Page 3 of 12".
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
CHARS_PER_TOKEN = 4

_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PAGE_MARKER = re.compile(
    r"^[-=_*]{0,4}\s*(?:page|pg)\.?\s+(\d+)(?:\s*(?:of|/)\s*\d+)?\s*[-=_*]{0,4}$",
    re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(
    r"^(?:section|part|schedule|appendix|addendum|attachment|exhibit|form)\s+"
    r"[0-9ivxlcdmA-Z][\w.\-]*(?:\s*[:\u2013\-]\s*.*)?$",
    re.IGNORECASE,
)
_KEYWORD_HEADING = re.compile(
    r"^(?:definitions|scope of work|scope|bid bond|bid security|security|"
    r"schedule of prices|price schedule|evaluation|evaluation criteria|"
    r"submission requirements|general conditions|special conditions|"
    r"deliverables|pricing|insurance|termination|warranty|form of tender|"
    r"instructions to bidders|general instructions|notes|summary)$",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_RULE_LINE = re.compile(r"^[-=_*]{3,}$")


@dataclass(frozen=True)
class Chunk:
    """One searchable slice of a document."""

    chunk_index: int
    section_label: str
    content: str
    token_estimate: int


def estimate_tokens(text: str) -> int:
    """Cheap token estimate, roughly four characters per token."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def clean_label(text: str) -> str:
    label = re.sub(r"\s+", " ", text.strip()).strip(" :#\t")
    return label[:200]


def classify_heading(line: str) -> str | None:
    """Return a section label if the line is a heading, else None."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None

    match = _MARKDOWN_HEADING.match(stripped)
    if match:
        return clean_label(match.group(2)) or None

    match = _PAGE_MARKER.match(stripped)
    if match:
        return f"Page {int(match.group(1))}"

    if _NUMBERED_HEADING.match(stripped):
        return clean_label(stripped)

    if _KEYWORD_HEADING.match(stripped.rstrip(":")):
        return clean_label(stripped.rstrip(":"))

    body = stripped.rstrip(":")
    letters = [character for character in body if character.isalpha()]
    if (
        letters
        and body == body.upper()
        and len(body) <= 80
        and len(body.split()) <= 12
        and sum(character.isupper() for character in letters) / len(letters) >= 0.9
        and not body.endswith((".", ",", ";", ")"))
    ):
        return clean_label(body)

    return None


def split_units(text: str) -> list[tuple[str, str]]:
    """Split a document into (section_label, paragraph) units."""
    units: list[tuple[str, str]] = []
    label = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        paragraph = re.sub(r"\s+", " ", " ".join(line.strip() for line in buffer)).strip()
        if paragraph:
            units.append((label, paragraph))
        buffer = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if _RULE_LINE.match(line):
            flush()
            continue
        heading = classify_heading(line)
        if heading is not None:
            flush()
            label = heading
            continue
        buffer.append(line)
    flush()
    return units


def split_sentences(text: str) -> list[str]:
    """Split on sentence boundaries, keeping the punctuation."""
    sentences = [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]
    return sentences or ([text.strip()] if text.strip() else [])


def _hard_wrap(text: str, size: int) -> list[str]:
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > size:
        cut = remaining.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return [piece for piece in pieces if piece]


def _split_long(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) <= size:
            pieces.append(sentence)
        else:
            pieces.extend(_hard_wrap(sentence, size))
    return [piece for piece in pieces if piece]


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    first_space = tail.find(" ")
    if 0 <= first_space < len(tail) // 2:
        tail = tail[first_space + 1 :]
    return tail.strip()


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def chunk_document(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    default_label: str = "",
) -> list[Chunk]:
    """Chunk one document. Returns [] for text that has no content."""
    _validate(chunk_size, chunk_overlap)
    units = split_units(text)
    if not units:
        return []

    chunks: list[Chunk] = []
    buffer = ""
    buffer_label = ""
    buffer_has_content = False

    def start(piece: str, label: str) -> None:
        nonlocal buffer, buffer_label, buffer_has_content
        if buffer and len(buffer) + 1 + len(piece) > chunk_size:
            buffer = ""
        buffer_label = label or default_label
        buffer = f"{buffer} {piece}".strip() if buffer else piece
        buffer_has_content = True

    def emit(carry_overlap: bool = True) -> None:
        nonlocal buffer, buffer_has_content
        body = buffer.strip()
        if body and buffer_has_content:
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    section_label=buffer_label or default_label,
                    content=body,
                    token_estimate=estimate_tokens(body),
                )
            )
            buffer = _overlap_tail(body, chunk_overlap) if carry_overlap else ""
        else:
            buffer = ""
        buffer_has_content = False

    for label, unit in units:
        for piece in _split_long(unit, chunk_size):
            piece = piece.strip()
            if not piece:
                continue
            if buffer_has_content and (label or default_label) != (
                buffer_label or default_label
            ):
                # A chunk never spans two sections, so its label is always exact.
                emit(carry_overlap=False)
            if not buffer_has_content:
                start(piece, label)
                continue
            if len(buffer) + 1 + len(piece) <= chunk_size:
                buffer = f"{buffer} {piece}"
                continue
            emit()
            start(piece, label)

    if buffer_has_content and buffer.strip():
        body = buffer.strip()
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                section_label=buffer_label or default_label,
                content=body,
                token_estimate=estimate_tokens(body),
            )
        )
    return chunks


def chunk_units(units: Iterable[tuple[str, str]], **kwargs) -> list[Chunk]:
    """Convenience wrapper for callers that already split the document."""
    text = "\n\n".join(f"{label}\n{body}" if label else body for label, body in units)
    return chunk_document(text, **kwargs)
