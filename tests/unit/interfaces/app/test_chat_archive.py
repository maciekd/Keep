"""The archive of one list's closed chats: what is written is read back as it was, and its
index finds a message exactly when the question would have found it in the log."""
import sqlite3

import pytest

from interfaces.app import ChatArchive as archive_module
from interfaces.app.ChatArchive import ChatArchive
from interfaces.app.ChatSearch import Query

DINNER = "d1" * 16
CAR = "ca" * 16


def said(item: dict) -> str:
    """What a search reads of an item here: a message's text, nothing of anything else."""
    return item.get("text", "") if item["kind"] == "user" else ""


def message(order: int, text: str) -> dict:
    return {"id": f"bubble-{order}", "kind": "user", "order": order, "at": 1_000_000.0 + order, "text": text}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "chats" / archive_module.FILE_NAME


@pytest.fixture
def archive(path):
    return ChatArchive(path, said)


class TestWhatIsKept:
    def test_a_chats_items_are_read_back_as_they_were_in_order(self, archive):
        items = [message(3, "And for Frances?"), message(1, "What is for dinner?"),
                 {"id": "reply-2", "kind": "assistant", "order": 2, "html": "<b>Pasta</b>.", "final": True,
                  "reaction": "👍", "images": [{"url": "/app/media/x.jpg", "width": 4, "height": 3}]}]
        assert archive.add(DINNER, items)
        assert archive.items(DINNER) == sorted(items, key=lambda item: item["order"])

    def test_a_chat_never_written_is_none_and_one_written_empty_is_empty(self, archive):
        assert archive.items(DINNER) is None
        assert archive.add(DINNER, [])
        assert archive.items(DINNER) == []
        assert archive.items(CAR) is None

    def test_nothing_is_made_on_disk_until_a_chat_is_written(self, archive, path):
        assert archive.items(DINNER) is None and archive.find(Query("dinner")) == []
        assert not path.exists()
        archive.add(DINNER, [message(1, "What is for dinner?")])
        assert path.is_file()

    def test_each_chat_has_its_own_items(self, archive):
        archive.add(DINNER, [message(1, "What is for dinner?")])
        archive.add(CAR, [message(2, "Is the car charged?"), message(3, "And locked?")])
        assert [item["order"] for item in archive.items(DINNER)] == [1]
        assert [item["order"] for item in archive.items(CAR)] == [2, 3]
        assert sorted(item["order"] for item in archive.all_items()) == [1, 2, 3]

    def test_a_chat_written_twice_is_there_once(self, archive):
        items = [message(1, "What is for dinner?"), message(2, "And for Frances?")]
        assert archive.add(DINNER, items) and archive.add(DINNER, items)
        assert archive.items(DINNER) == items
        assert archive.find(Query("dinner")) == [1]
        assert len(archive.all_items()) == 2

    def test_written_again_with_other_items_it_holds_only_those(self, archive):
        archive.add(DINNER, [message(1, "What is for dinner?"), message(2, "And for Frances?")])
        archive.add(DINNER, [message(1, "What is for lunch?")])
        assert archive.items(DINNER) == [message(1, "What is for lunch?")]
        assert archive.find(Query("dinner")) == [] and archive.find(Query("frances")) == []
        assert archive.find(Query("lunch")) == [1]

    def test_what_stood_at_a_chats_orders_goes_when_it_is_written(self, archive):
        """An order is one item's: a chat written over the orders of another takes its place there."""
        archive.add(CAR, [message(2, "Is the car charged?")])
        assert archive.add(DINNER, [message(1, "What is for dinner?"), message(3, "And for Frances?")])
        assert archive.items(CAR) == []
        assert archive.find(Query("car")) == []

    def test_the_highest_order_held(self, archive):
        assert archive.top() == 0
        archive.add(DINNER, [message(4, "What is for dinner?"), message(7, "And for Frances?")])
        archive.add(CAR, [message(2, "Is the car charged?")])
        assert archive.top() == 7

    def test_the_items_at_some_orders(self, archive, monkeypatch):
        monkeypatch.setattr(archive_module, "_BATCH", 2)    # asked for in more than one question
        archive.add(DINNER, [message(order, f"course {order}") for order in range(1, 8)])
        found = archive.at([2, 3, 5, 6, 7, 99])
        assert found == {order: message(order, f"course {order}") for order in (2, 3, 5, 6, 7)}
        assert archive.at([]) == {}

    def test_it_is_there_for_the_next_run(self, archive, path):
        archive.add(DINNER, [message(1, "What is for dinner?")])
        again = ChatArchive(path, said)
        assert again.items(DINNER) == [message(1, "What is for dinner?")]
        assert again.find(Query("dinner")) == [1]


TEXTS = [
    "What is for dinner?",
    "Försäkringen är betald, sa Ingeborg.",
    "FORSAKRINGEN AR BETALD",
    "Frances flies to Łódź on Friday",
    "The flat in Østerbro is free in May",
    "Write to m@mlab.test or carol@example.com",
    "the key snake_case_name in config.yaml",
    "KEP 47L is at 78 %",
    "I don't know — ask Charlotte's dentist",
    "Call +46701740605 before 17:30",
    "http://nas.local:8080/photos/2026-11-25",
    "İstanbul in March, 12 m² of balcony",
    "東京タワー at night",
    "🚗 charged ⚡ 80 %",
    "re-enter the pin; half-past nine",
    "dinner dinner dinner",
    "Dinnerplates and the dining table",
    "",
    "   ",
    "?!",
]
QUESTIONS = ["dinner", "din", "forsak", "försäk bet", "lodz", "oster", "m@mlab.test", "example", "snake case",
             "case", "config yaml", "47l", "47", "don't", "charlotte dent", "4670174", "17 30", "nas local 8080",
             "2026 11", "istanbul", "m2", "東京", "charged 80", "half past", "enter pin", "dining plates",
             "dinner table", "is", "in may", "frances friday", "xyzzy"]


class TestTheIndex:
    @pytest.fixture
    def filled(self, archive):
        archive.add(DINNER, [message(order, text) for order, text in enumerate(TEXTS, 1)])
        return archive

    @pytest.mark.parametrize("question", QUESTIONS)
    def test_a_message_is_found_in_the_archive_exactly_when_it_would_be_in_the_log(self, filled, question):
        """`Query.finds` reads the items still in the log, the index the archived ones: the two
        must answer alike, or archiving a chat would change what a search finds in it."""
        query = Query(question)
        in_the_log = [order for order, text in enumerate(TEXTS, 1) if query.finds(text)]
        assert sorted(filled.find(query)) == in_the_log

    def test_the_questions_above_find_something_and_not_everything(self, filled):
        """The comparison above says nothing over a set of questions that find nothing at all."""
        found = [len(filled.find(Query(question))) for question in QUESTIONS]
        assert sum(count > 0 for count in found) >= len(QUESTIONS) - 2
        assert max(found) < len(TEXTS)

    def test_an_item_nothing_is_said_of_is_never_found(self, archive):
        archive.add(CAR, [message(1, "Is the car charged?"),
                          {"id": "line-2", "kind": "command", "order": 2, "text": "get_car_status"}])
        assert archive.find(Query("car")) == [1]
        assert archive.find(Query("get_car_status")) == []
        assert [item["id"] for item in archive.items(CAR)] == ["bubble-1", "line-2"], "it is kept all the same"

    def test_an_index_of_another_version_is_written_anew_from_the_items(self, archive, path):
        archive.add(DINNER, [message(1, "What is for dinner?"), message(2, "And for Frances?")])
        conn = sqlite3.connect(path)
        with conn:
            conn.execute("DELETE FROM search")
            conn.execute(f"PRAGMA user_version = {archive_module.VERSION + 1}")
        conn.close()
        assert archive.find(Query("dinner")) == []
        again = ChatArchive(path, said)
        assert again.find(Query("dinner")) == [1] and again.find(Query("frances")) == [2]
        assert again.items(DINNER) == archive.items(DINNER)

    def test_written_anew_it_holds_what_is_said_of_an_item_now(self, archive, path):
        archive.add(DINNER, [message(1, "What is for dinner?"),
                             {"id": "reply-2", "kind": "assistant", "order": 2, "html": "Pasta."}])
        conn = sqlite3.connect(path)
        with conn:
            conn.execute(f"PRAGMA user_version = {archive_module.VERSION + 1}")
        conn.close()
        again = ChatArchive(path, lambda item: item.get("html", ""))
        assert again.find(Query("pasta")) == [2] and again.find(Query("dinner")) == []

    def test_an_index_of_this_version_is_left_as_it_is(self, archive, path):
        archive.add(DINNER, [message(1, "What is for dinner?")])
        again = ChatArchive(path, lambda item: "something else entirely")
        assert again.find(Query("dinner")) == [1] and again.find(Query("something")) == []


class TestAFileThatIsNoArchive:
    @pytest.fixture
    def broken(self, path):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"this is not a database, " * 200)
        return ChatArchive(path, said)

    def test_it_answers_nothing_and_raises_nothing(self, broken):
        assert broken.items(DINNER) is None
        assert broken.all_items() == []
        assert broken.find(Query("dinner")) == []
        assert broken.at([1, 2]) == {}
        assert broken.top() == 0

    def test_a_chat_that_cannot_be_written_is_said_so(self, broken):
        assert broken.add(DINNER, [message(1, "What is for dinner?")]) is False

    def test_a_chat_with_an_order_twice_is_not_written_at_all(self, archive):
        archive.add(CAR, [message(5, "Is the car charged?")])
        assert archive.add(DINNER, [message(1, "What is for dinner?"), message(1, "And for Frances?")]) is False
        assert archive.items(DINNER) is None and archive.find(Query("dinner")) == []
        assert archive.items(CAR) == [message(5, "Is the car charged?")], "what was there stays"
