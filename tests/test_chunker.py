"""Chunker tests. No network, no database, no model."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest

from app.chunker import (
    DEFAULT_CHUNK_SIZE,
    chunk_document,
    classify_heading,
    estimate_tokens,
    split_sentences,
    split_units,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


WATERMAIN = "halton_rfq_26_118_watermain.md"
ADDENDUM = "halton_rfq_26_118_addendum_1.md"
ELECTRICAL = "mississauga_rfp_2026_221_electrical.md"


def test_chunks_respect_size_and_are_indexed():
    chunks = chunk_document(fixture_text(WATERMAIN))
    assert len(chunks) >= 4
    assert all(len(chunk.content) <= DEFAULT_CHUNK_SIZE for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.content.strip() for chunk in chunks)


def test_smaller_chunk_size_produces_more_chunks():
    text = fixture_text(ELECTRICAL)
    wide = chunk_document(text, chunk_size=800, chunk_overlap=120)
    narrow = chunk_document(text, chunk_size=300, chunk_overlap=100)
    assert len(narrow) > len(wide)
    assert all(len(chunk.content) <= 300 for chunk in narrow)


def test_consecutive_chunks_share_overlap_text():
    paragraphs = [
        f"Paragraph {index}. " + "The contractor must submit documentation for review. " * 5
        for index in range(6)
    ]
    chunks = chunk_document("\n\n".join(paragraphs), chunk_size=500, chunk_overlap=80)
    assert len(chunks) >= 4
    for previous, current in itertools.pairwise(chunks):
        lead = " ".join(current.content.lower().split()[:3])
        assert lead, "chunk has no words"
        assert lead in previous.content.lower(), (
            f"chunk {current.chunk_index} does not start with overlap from "
            f"chunk {previous.chunk_index}"
        )


def test_heading_becomes_section_label():
    chunks = chunk_document(fixture_text(WATERMAIN))
    bond_chunk = next(chunk for chunk in chunks if "ten percent (10%)" in chunk.content)
    assert bond_chunk.section_label == "3. Bid security"


def test_addendum_chunk_keeps_its_own_label():
    chunks = chunk_document(fixture_text(ADDENDUM))
    revised = next(chunk for chunk in chunks if "five percent (5%)" in chunk.content)
    assert revised.section_label.startswith("Revision 1")
    assert "reduced" in revised.content
    assert "agreement to bond remains mandatory" in revised.content


def test_addendum_states_the_override_explicitly():
    chunks = chunk_document(fixture_text(ADDENDUM))
    text = " ".join(chunk.content for chunk in chunks)
    assert "reduced" in text
    assert "from ten percent (10%) to five percent (5%)" in text


def test_page_marker_becomes_section_label():
    text = "## Scope\nPage 2 of 9\nThe contractor supplies the pipe and valves.\n"
    chunks = chunk_document(text, chunk_size=200, chunk_overlap=20)
    assert chunks[0].section_label == "Page 2"


def test_page_marker_alone_does_not_create_a_chunk():
    chunks = chunk_document("Page 4 of 7\n")
    assert chunks == []


def test_empty_and_whitespace_text_return_no_chunks():
    assert chunk_document("") == []
    assert chunk_document("   \n\n \t\n") == []


def test_short_text_is_one_chunk():
    chunks = chunk_document("A single short sentence about a query.", chunk_size=800)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0


def test_single_long_paragraph_is_split_without_blank_lines():
    sentence = "The contractor must submit a bid bond with the quotation. "
    text = sentence * 40
    chunks = chunk_document(text, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 4
    assert all(len(chunk.content) <= 400 for chunk in chunks)


def test_one_giant_word_is_hard_wrapped():
    text = "x" * 1200
    chunks = chunk_document(text, chunk_size=300, chunk_overlap=40)
    assert len(chunks) == 4
    assert all(len(chunk.content) <= 300 for chunk in chunks)


def test_deterministic_output():
    text = fixture_text(ELECTRICAL)
    assert chunk_document(text) == chunk_document(text)


def test_token_estimate_matches_character_heuristic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 401) == 101
    chunk = chunk_document("word " * 100, chunk_size=800)[0]
    assert chunk.token_estimate == estimate_tokens(chunk.content)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        chunk_document("text", chunk_size=50)
    with pytest.raises(ValueError):
        chunk_document("text", chunk_size=400, chunk_overlap=400)


def test_split_units_tracks_labels_across_paragraphs():
    text = "## Pricing\nThe price schedule is attached.\n\nDelivery within 10 weeks.\n"
    units = split_units(text)
    assert units == [
        ("Pricing", "The price schedule is attached."),
        ("Pricing", "Delivery within 10 weeks."),
    ]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("## Scope of Work", "Scope of Work"),
        ("# Addendum No. 1", "Addendum No. 1"),
        ("Page 3 of 12", "Page 3"),
        ("SECTION 4: BID BOND", "SECTION 4: BID BOND"),
        ("BID BOND", "BID BOND"),
        ("The contractor shall supply all labour.", None),
        ("(a) supply and install the valve", None),
        ("Pricing:", "Pricing"),
    ],
)
def test_classify_heading(line: str, expected: str | None):
    assert classify_heading(line) == expected


def test_split_sentences_keeps_abbreviations_in_one_piece():
    sentences = split_sentences("Bids close at 14:00. The bond is 5%. Submit early.")
    assert sentences == ["Bids close at 14:00.", "The bond is 5%.", "Submit early."]


def test_no_heading_means_label_falls_back_to_default():
    chunks = chunk_document("Plain paragraph without a heading.\n", default_label="Bid summary")
    assert chunks[0].section_label == "Bid summary"


def test_heading_only_document_yields_no_chunks():
    assert chunk_document("# Title\n## Scope\n") == []


def test_body_words_are_never_dropped():
    """Headings become labels. Every body word still lands in a chunk."""
    text = fixture_text(WATERMAIN)
    body = " ".join(unit for _, unit in split_units(text))
    covered = " ".join(chunk.content for chunk in chunk_document(text))
    body_words = set(re.findall(r"[a-z0-9]+", body.lower()))
    covered_words = set(re.findall(r"[a-z0-9]+", covered.lower()))
    assert body_words <= covered_words
