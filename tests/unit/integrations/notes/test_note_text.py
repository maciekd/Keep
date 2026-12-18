import gzip

import pytest

from integrations.notes.NoteText import Attachment, OBJECT, TABLE_UTI, markdown
from tests.unit.integrations.notes.notes_fakes import BULLET, CHECK, HEADING, NUMBER, TITLE, body, message, run, table


def test_a_checklist_keeps_what_is_ticked():
    text = markdown(body(run("Packing\n", TITLE), run("Passports\n", CHECK, done=True), run("Charger", CHECK, done=False)), {})
    assert text == "# Packing\n- [x] Passports\n- [ ] Charger"


def test_one_run_over_several_paragraphs_styles_each_of_them():
    assert markdown(body(run("Milk\nEggs\n", BULLET), run("after the list")), {}) == "- Milk\n- Eggs\nafter the list"


def test_numbers_count_per_level_and_start_over_after_other_text():
    text = markdown(body(run("a\n", NUMBER), run("b\n", NUMBER, indent=1), run("c\n", NUMBER), run("d\n", NUMBER, indent=1),
                         run("text\n"), run("e", NUMBER)), {})
    assert text.splitlines() == ["1. a", "  1. b", "2. c", "  1. d", "text", "1. e"]


def test_a_run_after_an_emoji_starts_where_the_app_says():
    """Runs are counted in UTF-16 units, where an emoji is two."""
    assert markdown(body(run("🏠🏠 Home\n", HEADING), run("Boiler", BULLET)), {}) == "## 🏠🏠 Home\n- Boiler"


def test_a_paragraph_of_several_runs_has_one_prefix():
    text = markdown(body(run("see ", BULLET), run("the manual", BULLET, link="https://boiler.example/m"), run(" first", BULLET)), {})
    assert text == "- see [the manual](https://boiler.example/m) first"


def test_a_bare_address_is_not_linked_to_itself():
    assert markdown(body(run("https://boiler.example", link="https://boiler.example/")), {}) == "https://boiler.example"


def test_attachments_read_as_what_they_show():
    attachments = {"p": Attachment("public.jpeg", title="Label", text="Serial\n4711"),
                   "t": Attachment("com.apple.notes.inlinetextattachment.hashtag", alt="#house")}
    text = markdown(body(run(OBJECT, attachment=("p", "public.jpeg")), run(" "),
                         run(OBJECT, attachment=("t", "com.apple.notes.inlinetextattachment.hashtag")), run(" "),
                         run(OBJECT, attachment=("gone", "com.adobe.pdf"))), attachments)
    assert text == '[image "Label"; text in it: Serial 4711] #house [PDF]'


def test_a_table_is_put_in_the_order_shown_whatever_order_it_is_stored_in():
    rows = [["Room", "Paint"], ["Kitchen", "White|matt"], ["Hall", "Grey"]]
    note = body(run("Paint\n", TITLE), run(OBJECT, attachment=("t", TABLE_UTI)))
    text = markdown(note, {"t": Attachment(TABLE_UTI, table=table(rows, stored_rows=[2, 0, 1]))})
    assert text.splitlines()[-4:] == ["| Room | Paint |", "| --- | --- |", "| Kitchen | White\\|matt |", "| Hall | Grey |"]


# The ids are fixed because gzip stamps the time into its bytes: xdist's workers would collect different names.
@pytest.mark.parametrize("data", [None, b"junk", gzip.compress(message((2, message((3, b""))))),
                                  gzip.compress(message((2, message((3, message((3, message((13, b"")))))))))],
                         ids=["none", "junk", "empty document", "empty entry"])
def test_a_table_of_another_format_costs_the_table_and_not_the_note(data):
    text = markdown(body(run("before "), run(OBJECT, attachment=("t", TABLE_UTI)), run(" after")),
                    {"t": Attachment(TABLE_UTI, table=data)})
    assert text.startswith("before [") and text.endswith("] after") and "table" in text


@pytest.mark.parametrize("data", [b"", b"junk", gzip.compress(b"\xff\xff"), gzip.compress(message((1, 1)))],
                         ids=["empty", "junk", "gzipped junk", "no document"])
def test_a_body_of_another_format_is_refused(data):
    with pytest.raises(ValueError):
        markdown(data, {})


def test_a_link_preview_is_a_link_under_its_title():
    attachments = {"u": Attachment("public.url", title="Boiler manual", url="https://boiler.example/m"),
                   "bare": Attachment("public.url", url="https://boiler.example/parts")}
    text = markdown(body(run(OBJECT, attachment=("u", "public.url")), run(" "), run(OBJECT, attachment=("bare", "public.url"))),
                    attachments)
    assert text == "[Boiler manual](https://boiler.example/m) [https://boiler.example/parts](https://boiler.example/parts)"


@pytest.mark.parametrize("uti, shown", [("com.apple.paper.doc.scan", "scan"), ("com.apple.notes.gallery", "scan"),
                                        ("com.apple.paper", "drawing"), ("com.apple.drawing.2", "drawing")])
def test_a_scan_is_not_taken_for_the_drawing_its_type_starts_like(uti, shown):
    assert markdown(body(run(OBJECT, attachment=("a", uti))), {}) == f"[{shown}]"


def test_text_no_run_covers_is_not_lost():
    text, raw = run("Boiler")
    note = message((2, text + " pressure 1.5 bar"), (5, raw))
    assert markdown(gzip.compress(message((2, message((3, note))))), {}) == "Boiler pressure 1.5 bar"


@pytest.mark.parametrize("cut", range(1, 40))
def test_a_body_cut_short_is_refused_or_read_and_nothing_else(cut):
    """Whatever the bytes, the reader answers with text or a ValueError: NoteStore catches no other."""
    whole = gzip.decompress(body(run("Packing\n", TITLE), run("Passports", CHECK, done=True)))
    assert cut < len(whole)
    try:
        assert isinstance(markdown(gzip.compress(whole[:cut]), {}), str)
    except ValueError:
        pass
