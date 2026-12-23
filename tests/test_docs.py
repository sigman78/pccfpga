"""Documentation stays consistent with the spec and with itself (DEC-028)."""

from tools import check_ids, diagrams, gen_docs


def test_generated_tables_are_current():
    for path in gen_docs.DOC_PATHS:
        text = path.read_text(encoding="utf-8")
        assert gen_docs.generate(text) == text, f"{path.name}: run `just docs`"


def test_diagrams_are_current():
    sources = diagrams.read_sources()
    assert sources
    for name, source in sources.items():
        picture = (diagrams.FOLDER / f"{name}.svg").read_text(encoding="utf-8")
        assert picture.endswith(diagrams.stamp(source)), f"{name}: run `just diagrams`"
        # Only browsers understand these, and other viewers show black boxes.
        assert not [css for css in ("var(", "<style", "style=", "foreignObject") if css in picture]


def test_ids_are_consistent():
    assert check_ids.check(check_ids.read_sources()) == []


def test_id_checker_reports_problems():
    # Built from parts so the checker does not read these samples as real IDs.
    a, b = "ISA-" + "901", "ISA-" + "902"
    assert check_ids.check({"docs/isa.md": f"**{a}** text, see {a}"}) == []
    assert "more than once" in check_ids.check({"docs/isa.md": f"**{a}**\n**{a}**"})[0]
    assert "not defined" in check_ids.check({"docs/isa.md": b})[0]
    assert "must be defined in" in check_ids.check({"docs/issues.md": f"**{a}**"})[0]
