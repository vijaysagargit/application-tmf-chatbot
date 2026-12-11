from __future__ import annotations

from app.llm import is_not_found_answer, normalize_citations


def test_normalize_citations() -> None:
    assert (
        normalize_citations("See \u3010Part 1, p. 55\u3011 for details.")
        == "See [Part 1, p. 55] for details."
    )
    assert (
        normalize_citations("See (Part 2, p.41).")
        == "See [Part 2, p. 41]."
    )
    assert (
        normalize_citations("See [Part 3, p. 7].")
        == "See [Part 3, p. 7]."
    )
    assert (
        normalize_citations("See \u30101, p. 22\u3011 and \u30102, p. 55\u3011.")
        == "See [Part 1, p. 22] and [Part 2, p. 55]."
    )
    assert (
        normalize_citations("See (4, p.9).")
        == "See [Part 4, p. 9]."
    )
    assert (
        normalize_citations("See Part 5, p. 12 for details.")
        == "See [Part 5, p. 12] for details."
    )
    assert (
        normalize_citations("instead[Part 1, p. 55]")
        == "instead [Part 1, p. 55]"
    )
    assert (
        normalize_citations("\u201cmust be used\u201d[Part 1, p. 22]")
        == "\u201cmust be used\u201d [Part 1, p. 22]"
    )


def test_is_not_found_answer() -> None:
    assert is_not_found_answer(
        "I could not find this in the indexed TMF630 guidelines."
    )
    assert not is_not_found_answer("Return 201 Created. [Part 1, p. 22]")
