"""The doc guards share one slicer and one set of span parsers, tested here rather than
through them.

`conftest.doc_section`, `backticked` and `backticked_identifiers` decide what every doc test
parses. When one is wrong a guard fails deep inside its own regex with a misleading message,
which is why the rules are pinned directly, on a document and a few lines written for the
purpose: a `###` stops at the next `###` or `##`, a `##` runs through its `###` subsections
and stops at the next `##`, and an identifier is lower case with digits and underscores after
the first character — `null` included, since only the caller knows which words are
parameters.
"""

from __future__ import annotations

import pytest

from conftest import backticked, backticked_identifiers, doc_section

DOC = """# Top

preamble

## 1. One

first body

### 1.1 Sub

sub body

### 1.2 Sub two

second sub body

## 2. Two

two body

### 2.1 Deep

deep body
"""


@pytest.fixture()
def doc(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text(DOC, encoding="utf-8")
    return path


def test_a_subsection_stops_at_the_next_subsection(doc):
    section = doc_section("### 1.1 Sub", path=doc)

    assert section == "### 1.1 Sub\n\nsub body\n\n"
    assert "1.2" not in section


def test_a_subsection_stops_at_the_next_section(doc):
    """A `###` with no `###` after it must still stop at the `##` that follows."""
    section = doc_section("### 1.2 Sub two", path=doc)

    assert "second sub body" in section
    assert "## 2. Two" not in section and "two body" not in section


def test_a_section_runs_through_its_subsections(doc):
    section = doc_section("## 1. One", path=doc)

    assert "first body" in section
    assert "### 1.1 Sub" in section and "### 1.2 Sub two" in section
    assert "## 2. Two" not in section


def test_a_section_stops_at_the_next_section(doc):
    """A `##` must not be cut short by the `###` inside it."""
    section = doc_section("## 2. Two", path=doc)

    assert "### 2.1 Deep" in section and "deep body" in section
    assert section.endswith("deep body\n")


def test_one_line_collapses_the_wrapping(doc):
    wrapped = doc_section("## 1. One", path=doc)
    flat = doc_section("## 1. One", path=doc, one_line=True)

    assert "\n" in wrapped and "\n" not in flat
    assert "sub body ### 1.2 Sub two second sub body" in flat
    assert flat.split() == wrapped.split(), "collapsing may reflow, not reword"


def test_a_missing_heading_names_the_document_and_the_heading(doc):
    with pytest.raises(AssertionError, match=r"doc\.md has no '### 9\. 9 Absent' section"):
        doc_section("### 9. 9 Absent", path=doc)


# -- the backticked parsers the same guards read through ----------------------

def test_backticked_returns_every_span_in_order():
    """Placeholders, prose and paths all survive: the pad table needs the raw patterns."""
    line = "| `RF_P_MZM_L{i}_C{k}`, `RF_N_MZM_L{i}_C{k}` | 24 | `(12,0)` |"

    assert backticked(line) == ["RF_P_MZM_L{i}_C{k}", "RF_N_MZM_L{i}_C{k}", "(12,0)"]
    assert backticked("`host_interface.json → tbd` rows") == ["host_interface.json → tbd"]
    assert backticked("no spans here") == []
    assert backticked("`a` then `a` again") == ["a", "a"], "repeats are the caller's to judge"


def test_backticked_identifiers_keeps_only_bare_lower_case_names():
    """What a parameter name looks like: lower case, digits and underscores after the first."""
    text = "`dark_current` `rf2_signal` `K` `0.75·symbol_rate` `(12,0)` `_private` `MixedCase`"

    assert backticked_identifiers(text) == ["dark_current", "rf2_signal"]
    assert backticked_identifiers("`RF_P_MZM_L{i}_C{k}`") == []


def test_backticked_identifiers_keeps_prose_words_for_the_caller_to_filter():
    """`null` and `tbd` are identifiers by shape, so a guard intersects with the emitted rows
    rather than trusting the parser to know which words are parameters.
    """
    text = "four `null` rows in `host_interface.json → tbd`, not `tbd`"

    assert backticked_identifiers(text) == ["null", "tbd"]
    assert backticked(text) == ["null", "host_interface.json → tbd", "tbd"]
