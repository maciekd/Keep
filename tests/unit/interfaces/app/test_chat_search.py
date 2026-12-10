"""A search of the app's chats as a question and a text: which words the question has, when a
text answers it, and the stretch of the text shown for a hit. No database, no transcript."""
import unicodedata

import pytest

from interfaces.app.ChatSearch import ELLIPSIS, LEAD_CHARS, SNIPPET_CHARS, Query, fold, words


def shown(spans: list[dict]) -> str:
    return "".join(span["text"] for span in spans)


def marked(spans: list[dict]) -> list[str]:
    return [span["text"] for span in spans if span.get("hit")]


class TestWhatAnswers:
    def test_a_word_is_found_by_how_it_begins(self):
        assert Query("insur").finds("We renewed the car insurance in May.")
        assert not Query("surance").finds("We renewed the car insurance in May.")

    @pytest.mark.parametrize("asked, text", [
        ("FORSAK", "Försäkringen är betald"),
        ("försäk", "FORSAKRINGEN AR BETALD"),
        ("ang", "Ångström ringde"),
        ("ol", "Två öl till Ingeborg"),
        ("lodz", "Frances flies to Łódź on Friday"),
        ("osterbro", "The flat in Østerbro"),
        ("cafe", "Charlotte booked the café"),
        ("istanbul", "İstanbul in March"),
    ])
    def test_neither_the_case_nor_the_accents_stand_in_the_way(self, asked, text):
        assert Query(asked).finds(text)

    def test_every_word_of_the_question_has_to_be_there(self):
        assert Query("car door").finds("The door of the car is locked.")
        assert not Query("car door").finds("The car is charged.")

    def test_the_words_may_stand_in_any_order_and_anywhere(self):
        assert Query("locked car").finds("Is the car in the garage locked?")

    def test_what_is_between_the_words_is_not_asked_for(self):
        assert Query("m@mlab.test").finds("Write to m@mlab.test about it")
        assert Query("snake case").finds("the key snake_case_name")
        assert Query("don't").finds("I don't know")

    @pytest.mark.parametrize("asked", ["", " ", "a", "?!", "…", "_"])
    def test_a_question_under_two_letters_asks_nothing(self, asked):
        query = Query(asked)
        assert not query and query.words == []

    def test_two_letters_are_a_question_however_they_are_typed(self):
        assert Query("ab") and Query("a b") and Query("47")

    def test_a_word_asked_twice_is_asked_once(self):
        assert Query("Car car CAR").words == ["car"]

    def test_the_words_of_a_text_are_what_the_question_is_compared_with(self):
        text = "Köp 2 l mjölk — och KEP 47L!"
        assert words(text) == ["kop", "2", "l", "mjolk", "och", "kep", "47l"]
        assert all(Query(word).finds(text) for word in words(text) if len(word) > 1)


class TestTheSnippet:
    def test_a_short_text_is_shown_whole_with_the_hit_marked(self):
        spans = Query("insur").snippet("We renewed the car insurance in May.")
        assert shown(spans) == "We renewed the car insurance in May."
        assert marked(spans) == ["insur"]

    def test_the_mark_is_on_what_was_typed_in_the_texts_own_letters(self):
        assert marked(Query("fors").snippet("Försäkringen är betald")) == ["Förs"]
        assert marked(Query("INSUR").snippet("the Insurance")) == ["Insur"]

    def test_every_word_of_the_question_is_marked_wherever_it_is_found(self):
        spans = Query("car lock").snippet("The car is locked. Charlotte locked the other car too.")
        assert marked(spans) == ["car", "lock", "lock", "car"]

    def test_a_word_two_of_the_question_begin_is_marked_as_far_as_the_longer_one(self):
        assert marked(Query("in insur").snippet("The insurance runs out in May")) == ["insur", "in"]

    def test_the_rows_of_a_text_are_shown_as_one(self):
        spans = Query("milk").snippet("Buy:\n\n- milk\n-   eggs")
        assert shown(spans) == "Buy: - milk - eggs"

    def test_a_long_text_is_cut_around_its_first_hit(self):
        text = " ".join(["Frances asked about the summer house and the boat."] * 6
                        + ["The dentist can see Ingeborg on Thursday."]
                        + ["Marcus will drive her there after school."] * 6)
        spans = Query("dentist").snippet(text)
        assert spans[0] == {"text": ELLIPSIS} and spans[-1] == {"text": ELLIPSIS}
        inner = shown(spans[1:-1])
        assert inner in text and len(inner) <= SNIPPET_CHARS
        assert marked(spans) == ["dentist"]
        assert inner.index("dentist") <= LEAD_CHARS, "the hit stands near the head of what is shown"

    def test_a_cut_falls_between_two_words(self):
        text = " ".join(["Frances asked about the summer house and the boat."] * 12)
        spans = Query("boat").snippet(text)
        inner = shown([span for span in spans if span["text"] != ELLIPSIS])
        assert f" {inner} " in f" {text} "

    def test_an_end_that_is_not_cut_has_no_ellipsis(self):
        head = Query("frances").snippet("Frances " + "asked about the boat again " * 12)
        tail = Query("boat").snippet("she asked and asked again " * 12 + "about the boat")
        assert head[0]["text"] != ELLIPSIS and head[-1] == {"text": ELLIPSIS}
        assert tail[0] == {"text": ELLIPSIS} and tail[-1]["text"] != ELLIPSIS

    def test_a_hit_past_the_cut_is_not_shown(self):
        text = "The car is charged. " + "Nothing else happened today. " * 10 + "The car is locked."
        spans = Query("car").snippet(text)
        assert marked(spans) == ["car"] and "locked" not in shown(spans)

    def test_a_text_without_a_hit_is_shown_from_its_start(self):
        text = "Winter tyres for the estate car, fitted on the first Saturday of November. " * 4
        spans = Query("dentist").snippet(text)
        assert marked(spans) == []
        assert shown(spans).startswith("Winter tyres") and spans[-1] == {"text": ELLIPSIS}

    def test_a_text_typed_with_its_accents_apart_is_shown_with_them_joined(self):
        apart = unicodedata.normalize("NFD", "Försäkringen är betald")
        spans = Query("fors").snippet(apart)
        assert shown(spans) == "Försäkringen är betald" and marked(spans) == ["Förs"]

    def test_the_spans_are_text_and_a_hit_a_contract_with_the_apps(self):
        spans = Query("car").snippet("Is the car charged?")
        assert spans == [{"text": "Is the "}, {"text": "car", "hit": True}, {"text": " charged?"}]


class TestLettersUnicodeTakesApart:
    @pytest.mark.xfail(strict=True, reason="ChatSearch.fold lowers the text before NFKD takes its compatibility letters "
                                           "apart: № becomes 'No', ™ 'TM', ℌ 'H' — capitals no typed question has, so "
                                           "Query.finds misses in the log what the archive's index (which folds case "
                                           "itself) finds once the chat is archived")
    @pytest.mark.parametrize("asked, text", [("no 5", "Faktura № 5 är betald"), ("acmetm", "A parcel from Acme™"),
                                             ("hello", "ℌello from Frances")])
    def test_what_they_spell_is_found_as_typed(self, asked, text):
        assert Query(asked).finds(text)
        assert words(text) == [word.lower() for word in words(text)], "the index holds what the question is folded to"

    @pytest.mark.xfail(strict=True, reason="Query.snippet looks for the words in the text unfolded, where an accent "
                                           "with no letter of its own (Yoruba ọ̀rẹ́, Hebrew and Arabic points) ends "
                                           "the word: the message is found and its hit is neither marked nor what "
                                           "the snippet is cut around")
    def test_a_hit_in_a_word_whose_accents_stay_apart_is_marked(self):
        text = "Winter tyres for the estate car, fitted on the first Saturday of November. " * 3 + "Ingeborg said ọ̀rẹ́ mi."
        query = Query("ore")
        assert query.finds(text)
        spans = query.snippet(text)
        assert [fold(hit) for hit in marked(spans)] == ["ore"]
        assert "Ingeborg said" in shown(spans), "cut around the hit, not shown from the text's start"
