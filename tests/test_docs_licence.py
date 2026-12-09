"""Hold every docs page to the one licence notice that names the holder.

Each page in ``docs/`` is read on its own, and the page itself is often the copy a reader
sees: a Freebuff artifact is regenerated from one of them, and the rest are linked from the
README. The notice at the foot of a page is prose — no model field, no table cell — so
nothing else in the suite notices if a page is rewritten without it, or if one page starts
naming a different holder. That is the drift this file prevents.

The first test compares each page's last line with one string. The second reads that line
back and checks its three parts, so a failure says which part is wrong rather than only that
the line differs. That string is not typed here: the terms come from the title line of
``LICENSE`` and the year and the holder from its copyright line, so the whole claim is
written in one place only and one edit cannot leave the notice and the file saying
different things.

The README states the licence in its own ``## Licence`` section rather than in a closing
line, and links the file instead of naming it in prose, so it gets the same three checks
over that section. It is the first page most readers open, so a section that lost the
holder would be the most visible drift of all.

``pyproject.toml`` is the one holder claim none of the walks above can see: it is not a
docs page and not the licence file, but it is what a package manager shows as the author,
so it is checked from the ``[project]`` table it actually writes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import DOCS, ROOT, doc_section

LICENCE = ROOT / "LICENSE"

#: The title line of ``LICENSE``: the one place the terms are named.
_TITLE = re.compile(r"^(?P<terms>\S.*?) License$", re.M)

#: The copyright line of ``LICENSE``: the one place the holder and the year are written.
_COPYRIGHT = re.compile(r"^Copyright \(c\) (?P<year>\d{4}) (?P<holder>\S.*)$", re.M)


def _licence_lines() -> tuple[re.Match[str], re.Match[str]]:
    """The title and copyright lines of ``LICENSE``, read when this module is imported.

    Read here so a licence file with neither line fails collection instead of letting the
    notice fall back to a stale copy of the terms, the year or the name. Both come from one
    read of the file, so the notice cannot mix a title from one edit with a holder from
    another.
    """
    text = LICENCE.read_text(encoding="utf-8")
    title = _TITLE.search(text)
    assert title is not None, (
        "LICENSE has no '<terms> License' title line to read the terms from: "
        f"{text.splitlines()[:3]!r}"
    )
    copyright_ = _COPYRIGHT.search(text)
    assert copyright_ is not None, (
        "LICENSE has no 'Copyright (c) <year> <holder>' line to derive the notice from: "
        f"{text.splitlines()[:3]!r}"
    )
    return title, copyright_


_TITLE_LINE, _COPYRIGHT_LINE = _licence_lines()

#: The terms, as the title line names them, without its trailing ``License`` word.
TERMS = _TITLE_LINE["terms"].strip()
YEAR = _COPYRIGHT_LINE["year"]
HOLDER_NAME = _COPYRIGHT_LINE["holder"].strip()

#: The holder and year the notice has to carry, in the form the pages use.
HOLDER = f"© {YEAR} {HOLDER_NAME}"

#: The notice every page ends with. Built from ``LICENSE``, so a page cannot paraphrase it
#: and still pass, and a new year or holder is one edit in the file that grants the terms.
NOTICE = f"{TERMS}, {HOLDER}. See `LICENSE` in the repository root."


def _last_line(path: Path) -> str:
    """The last non-empty line of a page, as written, with its line ending removed."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return next(line for line in reversed(lines) if line)


README = ROOT / "README.md"
PYPROJECT = ROOT / "pyproject.toml"


def _pages() -> list[Path]:
    """Every markdown page in ``docs/``, so a new one is covered the moment it lands."""
    pages = sorted(DOCS.glob("*.md"))
    assert pages, "docs/ has no markdown pages: this guard now checks nothing"
    return pages


def test_every_docs_page_ends_with_the_licence_notice():
    """A page that drops the notice fails here, whichever page it is.

    The notice is what tells a reader of one page who holds the copyright and under what
    terms, without opening the repository. It was added page by page and each addition was
    its own commit, so four pages could have kept an older ending while the fifth changed:
    this walks the directory instead, which is also why a sixth page needs no edit here.
    """
    missing = [page.name for page in _pages() if _last_line(page) != NOTICE]

    assert not missing, (
        "docs pages that do not end with the licence notice "
        f"{NOTICE!r}: " + ", ".join(missing)
    )


@pytest.mark.parametrize("page", _pages(), ids=lambda page: page.name)
def test_each_page_last_line_names_the_terms_and_the_holder(page: Path):
    """The last line of every page, read from the file, carries the three parts.

    Read from the file rather than from ``NOTICE``: a test that asserts parts of the
    constant above only checks the constant against itself, and passes on a page with no
    notice at all. Here the line under test is the page's own, so the assert names the page
    and the part that is wrong — the terms, the holder, or where the terms are.
    """
    last = _last_line(page)

    assert last.startswith(TERMS), (
        f"{page.name} no longer ends with the {TERMS} terms: {last!r}"
    )
    assert HOLDER in last, f"{page.name} no longer names the holder {HOLDER!r}: {last!r}"
    assert "`LICENSE`" in last, f"{page.name} no longer points at LICENSE: {last!r}"


def test_readme_licence_section_names_the_terms_and_the_holder():
    """The README's licence section carries the terms, the holder and the file, as pages do.

    Read from the section's text, not from ``NOTICE``: the README words the line for a
    reader who is already on the page, so it links ``LICENSE`` where the docs name it, and
    a comparison with the docs string would fail on that link alone. What must not change
    is the three things a reader needs: the terms, who holds them, and where they are.
    """
    section = doc_section("## Licence", path=README, one_line=True)

    assert TERMS in section, (
        f"README's Licence section no longer names the {TERMS} terms: {section!r}"
    )
    assert HOLDER in section, (
        f"README's Licence section no longer names the holder {HOLDER!r}: {section!r}"
    )
    assert "`LICENSE`" in section, (
        f"README's Licence section no longer points at LICENSE: {section!r}"
    )


def _project_table() -> str:
    """The ``[project]`` table of ``pyproject.toml``, up to the next table header.

    Read as text rather than parsed: ``tomllib`` arrived in Python 3.11 and this package
    still allows 3.10, and the three lines that matter sit in one table, so slicing to the
    next ``[`` header is enough to keep a name in ``[project.urls]`` from passing.
    """
    text = PYPROJECT.read_text(encoding="utf-8")
    start = text.find("[project]")
    assert start >= 0, "pyproject.toml has no [project] table"
    rest = text[start + len("[project]") :]
    end = rest.find("\n[")
    return rest if end < 0 else rest[:end]


def test_pyproject_names_the_holder_and_the_licence_terms():
    """The package metadata names the holder in ``LICENSE`` as author and its terms as licence.

    This is the claim a reader meets before any page: the author and licence a package
    manager shows for an installed ``pta``. It is also the only holder claim the docs walk
    and the ``LICENSE`` test cannot see, so a name dropped or swapped here would leave
    every other guard green while the metadata said something else. The name is read from
    ``LICENSE`` rather than typed, and so is the licence name, so the metadata cannot credit
    one person, or claim one set of terms, while the file that grants them says another.
    """
    table = _project_table()
    authors = re.search(r"^authors\s*=\s*\[(?P<block>.*?)\]", table, re.M | re.S)

    assert authors is not None, f"pyproject.toml [project] has no authors list: {table!r}"
    assert re.search(rf'name\s*=\s*"{re.escape(HOLDER_NAME)}"', authors["block"]), (
        f"pyproject.toml does not name {HOLDER_NAME} as an author, the holder in LICENSE, "
        f"so an installed pta would credit someone else: {authors['block'].strip()!r}"
    )
    assert re.search(rf'^license\s*=\s*"{re.escape(TERMS)}"', table, re.M), (
        f"pyproject.toml [project] no longer declares license = \"{TERMS}\", the terms in "
        "LICENSE, so the metadata and the grant would disagree"
    )
    files = re.search(r"^license-files\s*=\s*\[(?P<block>.*?)\]", table, re.M | re.S)

    assert files is not None, "pyproject.toml [project] has no license-files list"
    assert '"LICENSE"' in files["block"], (
        "pyproject.toml no longer ships LICENSE with the package, so an installed pta "
        "would point a reader at terms that are not there: "
        f"{files['block'].strip()!r}"
    )


def test_the_notice_agrees_with_the_licence_file():
    """``LICENSE`` is where the terms are granted, so the page and the file must agree.

    A page can only be as right as the file it points at: if the licence line's holder or
    year changes, every page's notice is stale at once and no page is edited, which is a
    failure the walk over ``docs/`` cannot see by itself. The year and the holder in
    ``NOTICE`` are now read from these lines, so what is left to hold is that the file is
    still the same grant, in the one form the parses above accept.
    """
    licence = LICENCE.read_text(encoding="utf-8")

    assert licence.startswith(f"{TERMS} License"), (
        f"LICENSE no longer opens with the {TERMS} grant the pages name"
    )
    assert f"Copyright (c) {YEAR} {HOLDER_NAME}" in licence, (
        f"LICENSE no longer names {HOLDER_NAME} as the {YEAR} holder, so the notice at the "
        "foot of each docs page points a reader at terms that say something else"
    )
