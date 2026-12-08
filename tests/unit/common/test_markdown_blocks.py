"""MarkdownBlocks: markdown read as blocks of styled spans — the sections that divide a document
and their sizes, what each mark makes of its text, and where in its source line a span starts."""
import pytest

from common import MarkdownBlocks
from common.MarkdownBlocks import BAND, Span, inline, lit, parse, text_of


def kinds(document) -> list[str]:
    return [block.kind for block in document.blocks]


def only(document, kind: str):
    found = [block for block in document.blocks if block.kind == kind]
    assert len(found) == 1, f"{len(found)} {kind} blocks"
    return found[0]


def styles(spans) -> list[tuple]:
    """Each span as (text, the names of the marks it carries)."""
    names = ("bold", "italic", "code", "struck", "key", "secret")
    return [(span.text, tuple(name for name in names if getattr(span, name)) + (("href",) if span.href else ()))
            for span in spans]


@pytest.mark.unit
class TestSections:
    BANK = ["# The Family", "Marcus likes tea.", "", "## People", "- Charlotte", "- Frances", "## Rules", "Lights off."]

    def test_the_level_that_repeats_divides_the_document_and_a_lone_title_stands_above_it(self):
        headings = parse(self.BANK).headings
        assert [(h.title, h.depth) for h in headings] == [("The Family", -1), ("People", 0), ("Rules", 0)]

    def test_a_level_that_occurs_once_divides_a_document_with_no_repeated_one(self):
        headings = parse(["## Only", "text", "### Part"]).headings
        assert [(h.title, h.depth) for h in headings] == [("Only", 0), ("Part", 1)]

    def test_the_caller_may_name_the_dividing_level(self):
        """One procedure with two parts: left alone the parts would be the sections."""
        lines = ["## courier", "### Booking", "call", "### Paying", "card"]
        assert [h.depth for h in parse(lines).headings] == [-1, 0, 0]
        assert [h.depth for h in parse(lines, top=2).headings] == [0, 1, 1]

    def test_each_section_takes_the_next_accent_and_its_blocks_carry_it(self):
        document = parse(self.BANK)
        by_line = {block.line: block.accent for block in document.blocks}
        assert by_line[4] == by_line[5] == 0, "the bullets under People"
        assert by_line[6] == by_line[7] == 1, "Rules and its text"
        assert [h.accent for h in document.headings if h.depth == 0] == [0, 1]

    def test_a_section_ends_before_the_next_heading_at_its_level_and_measures_what_is_between(self):
        title, people, rules = parse(self.BANK).headings
        assert (people.line, people.until) == (3, 6) and (rules.line, rules.until) == (6, len(self.BANK))
        assert people.size == sum(len(line) for line in self.BANK[3:6])
        assert title.until == len(self.BANK) and title.size == sum(len(line) for line in self.BANK)

    def test_a_part_ends_where_its_section_does(self):
        part = parse(["## A", "### A1", "one", "## B", "two"]).headings[1]
        assert (part.title, part.until) == ("A1", 3)

    def test_a_heading_inside_a_fence_is_code_and_no_section(self):
        document = parse(["## A", "```", "## not one", "```", "## B"])
        assert [h.title for h in document.headings] == ["A", "B"]
        assert text_of(only(document, MarkdownBlocks.CODE).spans) == "## not one"

    def test_a_headings_title_loses_its_marks(self):
        assert parse(["## The **big** `plan` ##"]).headings[0].title == "The big plan"


@pytest.mark.unit
class TestLines:
    def test_every_line_is_a_block_of_its_kind_and_a_fence_line_none(self):
        document = parse(["# T", "", "text", "- dot", "1. one", "> said", "---", "```", "code", "```", "| a |"])
        assert kinds(document) == ["heading", "blank", "text", "bullet", "numbered", "quote", "rule", "code", "table"]
        assert [block.line for block in document.blocks] == [0, 1, 2, 3, 4, 5, 6, 8, 10]

    def test_a_bullets_label_is_its_key_and_the_rest_is_not(self):
        bullet = only(parse(["- Mobile: on the hall shelf"]), "bullet")
        assert styles(bullet.spans) == [("Mobile:", ("key",)), (" on the hall shelf", ())]

    def test_a_colon_inside_a_sentence_is_no_label(self):
        bullet = only(parse(["- 07:30 the school bus"]), "bullet")
        assert not any(span.key for span in bullet.spans)

    def test_a_marked_label_keeps_its_mark_and_is_no_key(self):
        bullet = only(parse(["- **Mobile:** on the shelf"]), "bullet")
        assert styles(bullet.spans)[0] == ("Mobile:", ("bold",))

    @pytest.mark.parametrize("line,task", [("- [ ] call Ingeborg", "open"), ("- [x] call Ingeborg", "done"),
                                           ("- [X] call Ingeborg", "done"), ("- call Ingeborg", "")])
    def test_a_task_says_whether_it_is_done_and_loses_its_box(self, line, task):
        bullet = only(parse([line]), "bullet")
        assert bullet.task == task and text_of(bullet.spans) == "call Ingeborg"

    def test_a_numbered_item_keeps_its_marker_apart_from_its_text(self):
        first, second = parse(["1. boil", "2) pour"]).blocks
        assert (first.marker, text_of(first.spans)) == ("1.", "boil")
        assert (second.marker, text_of(second.spans)) == ("2)", "pour")

    def test_a_nested_line_says_how_far_in_it_stands_and_no_further_than_the_limit(self):
        shallow, deep, text = parse(["  - one", " " * 40 + "- two", "    three"]).blocks
        assert (shallow.indent, text.indent) == (2, 4)
        assert deep.indent == MarkdownBlocks.MAX_INDENT

    def test_a_tab_counts_as_the_columns_it_spans(self):
        document = parse(["\t- one"])
        assert document.blocks[0].indent == MarkdownBlocks.TAB_WIDTH
        assert document.lines == [" " * MarkdownBlocks.TAB_WIDTH + "- one"]


@pytest.mark.unit
class TestTables:
    def test_the_row_over_a_rule_row_is_the_header(self):
        header, rule, row = parse(["| Wine | Year |", "|------|:----:|", "| Barolo | 2019 |"]).blocks
        assert (header.header, header.rule) == (True, False)
        assert (rule.header, rule.rule) == (False, True)
        assert (row.header, row.rule) == (False, False)
        assert [text_of(cell) for cell in row.cells] == ["Barolo", "2019"]

    def test_a_table_without_a_rule_row_has_no_header(self):
        rows = parse(["| Barolo | 2019 |", "| Chablis | 2022 |"]).blocks
        assert not any(row.header or row.rule for row in rows)

    def test_the_rows_of_one_table_name_the_line_it_starts_at(self):
        document = parse(["| a |", "| b |", "between", "| c |"])
        assert [block.table for block in document.blocks] == [0, 0, -1, 3]

    def test_a_cells_marks_are_read_and_its_spans_start_where_the_cell_does(self):
        line = "| **Barolo** | 2019 |"
        wine, year = parse([line]).blocks[0].cells
        assert styles(wine) == [("Barolo", ("bold",))]
        assert line[year[0].start:].startswith("2019")


@pytest.mark.unit
class TestInlineMarks:
    def test_each_mark_styles_its_text_and_is_gone(self):
        spans = inline("**bold** *slanted* _also_ `code` ~~gone~~")
        assert styles(spans) == [("bold", ("bold",)), (" ", ()), ("slanted", ("italic",)), (" ", ()), ("also", ("italic",)),
                                 (" ", ()), ("code", ("code",)), (" ", ()), ("gone", ("struck",))]

    def test_marks_nest(self):
        assert styles(inline("**very *much* so**")) == [("very ", ("bold",)), ("much", ("bold", "italic")), (" so", ("bold",))]

    @pytest.mark.parametrize("text", ["a **b", "a ~~b", "a *b", "a `b", "2 * 3", "snake_case_name", "[not a link]"])
    def test_a_mark_left_unclosed_is_text(self, text):
        assert styles(inline(text)) == [(text, ())]

    def test_an_escaped_mark_is_the_character_itself(self):
        assert text_of(inline(r"\*not slanted\*")) == "*not slanted*"
        assert not any(span.italic for span in inline(r"\*not slanted\*"))

    def test_a_link_keeps_its_words_and_where_it_leads(self):
        spans = inline("see [the shop](https://shop.example/cart) now")
        assert styles(spans) == [("see ", ()), ("the shop", ("href",)), (" now", ())]
        assert spans[1].href == "https://shop.example/cart"

    def test_a_bare_address_is_a_link_without_the_full_stop_after_it(self):
        spans = inline("at https://shop.example/cart.")
        assert [(span.text, span.href) for span in spans] == [("at ", None), ("https://shop.example/cart",) * 2, (".", None)]

    def test_code_keeps_the_marks_inside_it(self):
        assert styles(inline("`**kept**`")) == [("**kept**", ("code",))]

    def test_a_span_starts_where_its_text_stands_in_the_source_line(self):
        line = "- Mobile: **070** then `code` and [link](https://shop.example)"
        bullet = only(parse([line]), "bullet")
        assert len(bullet.spans) > 4
        for span in bullet.spans:
            assert line[span.start:span.start + len(span.text)] == span.text

    def test_the_offset_is_where_the_text_starts_in_its_line(self):
        assert [span.start for span in inline("a **b** c", offset=10)] == [10, 14, 17]


@pytest.mark.unit
class TestLit:
    def test_a_range_inside_a_span_cuts_it_in_three(self):
        spans = lit([Span("ring 0605 now", 4, bold=True)], [(9, 13)])
        assert styles(spans) == [("ring ", ("bold",)), ("0605", ("bold", "secret")), (" now", ("bold",))]
        assert [span.start for span in spans] == [4, 9, 13]

    def test_a_range_across_two_spans_marks_its_part_of_each(self):
        spans = lit([Span("ring 06", 0), Span("05 now", 9, bold=True)], [(5, 11)])
        assert styles(spans) == [("ring ", ()), ("06", ("secret",)), ("05", ("bold", "secret")), (" now", ("bold",))]

    def test_a_range_elsewhere_leaves_the_spans_as_they_were(self):
        spans = [Span("ring now", 0)]
        assert lit(spans, [(40, 44)]) == spans and lit(spans, []) == spans

    def test_the_text_reads_the_same_after_marking(self):
        spans = inline("call **+46 70** and `wait`")
        assert text_of(lit(spans, [(3, 9), (15, 22)])) == text_of(spans)


@pytest.mark.unit
class TestBands:
    LINES = ["## People", "Marcus", "Frances is allergic to cats."]

    def test_a_band_stands_before_its_line_and_what_follows_carries_its_accent(self):
        document = parse(self.LINES, {2: ("New notes", "1 note")})
        assert kinds(document) == ["heading", "text", "band", "text"]
        band = only(document, "band")
        assert (band.line, band.title, band.detail) == (2, "New notes", "1 note")
        assert document.blocks[-1].accent == BAND and document.blocks[1].accent == 0

    def test_a_band_is_in_the_outline_and_ends_the_section_before_it(self):
        people, notes = parse(self.LINES, {2: ("New notes", "1 note")}).headings
        assert people.until == 2
        assert (notes.title, notes.level, notes.depth, notes.line, notes.until) == ("New notes", 0, 0, 2, 3)
        assert notes.size == len(self.LINES[2])

    def test_a_section_after_a_band_takes_up_the_accents_where_they_were(self):
        document = parse(self.LINES + ["## Rules", "quiet"], {2: ("New notes", "")})
        assert [h.accent for h in document.headings] == [0, BAND, 1]

    def test_a_band_ends_a_table(self):
        document = parse(["| a |", "| b |"], {1: ("New notes", "")})
        assert [block.table for block in document.blocks if block.kind == "table"] == [0, 1]


@pytest.mark.unit
class TestRemovedLines:
    """A line a diff shows that the document no longer has: read, but no part of its structure."""

    def test_a_removed_heading_is_a_ghost_and_opens_no_section(self):
        document = parse(["## A", "one", "## Gone", "two", "## B"], removed=frozenset({2}))
        assert [h.title for h in document.headings] == ["A", "B"]
        ghost = document.blocks[2]
        assert (ghost.kind, ghost.ghost, ghost.accent) == ("heading", True, 0)
        assert document.blocks[3].accent == 0, "what follows it is still under A"

    def test_a_removed_line_adds_nothing_to_its_sections_size(self):
        lines = ["## A", "kept", "dropped long ago"]
        assert parse(lines, removed=frozenset({2})).headings[0].size == len("## A") + len("kept")

    def test_a_removed_heading_does_not_count_towards_the_dividing_level(self):
        lines = ["# Title", "## A", "## Gone"]
        assert [h.depth for h in parse(lines).headings] == [-1, 0, 0]
        assert [h.depth for h in parse(lines, removed=frozenset({2})).headings] == [0, 1]

    def test_a_removed_fence_opens_no_code(self):
        document = parse(["```", "still text"], removed=frozenset({0}))
        assert "code" not in kinds(document) and document.blocks[-1].kind == "text"
