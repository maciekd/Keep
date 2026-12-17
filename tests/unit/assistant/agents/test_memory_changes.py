"""What a curation's row says became of the memos, the procedures and the watch list."""
from datetime import date

import pytest
from unittest.mock import Mock, patch

from assistant.agents import LongTermMemoryCurator as curator_mod
from assistant.agents.LongTermMemoryCurator import LongTermMemoryCurator
from assistant.agents.MemoryChanges import NAMES_SHOWN, MemoryChanges, title


@pytest.fixture
def run(tmp_path):
    """Runs a command block against a memory of its own; returns the changes it noted."""
    curator = LongTermMemoryCurator(llm=Mock(), test_mode=True, memory_file_path=str(tmp_path / "bank.md"),
                                    watchlist_dir=tmp_path / "watchlist", procedures_dir=tmp_path / "procedures",
                                    memos_dir=tmp_path / "memos")

    def run(block, changes=None):
        changes = changes or MemoryChanges()
        curator.run_commands(block, log_dir=tmp_path / "log", changes=changes)
        return changes
    return run


def test_a_save_is_an_addition_the_first_time_and_an_update_after(run):
    save = 'save_memo("Wine List", "ordering wine", """Barolo""")'
    assert run(save).lines() == ["Memos: wine-list added"]
    assert run(save).lines() == ["Memos: wine-list updated"]


def test_each_part_has_its_line(run):
    run('save_watch("parcel", "ordered")\nsave_procedure("checkout", "paying", """open the cart""")')
    changes = run('delete_watch("parcel", "delivered")\nprocedure_note("checkout", "log in first")\n'
                  'save_watch("plumber", "comes Friday")')
    assert changes.lines() == ["Procedures: checkout updated", "Watch list: plumber added · parcel removed"]


def test_a_document_is_named_once_by_what_became_of_it(run):
    changes = run('save_watch("parcel", "ordered")\nsave_watch("plumber", "asked")')
    run('save_watch("plumber", "comes Friday")\ndelete_watch("parcel", "delivered")', changes)
    assert changes.lines() == ["Watch list: plumber added"]


def test_a_refused_command_is_counted_and_changes_nothing(run):
    lines = run('delete_memo("ski-trip")').lines()
    assert len(lines) == 1 and lines[0].endswith(": 1")


def test_many_names_are_cut_to_a_count(run):
    line, = run("\n".join(f'save_watch("item-{n}", "x")' for n in range(NAMES_SHOWN + 3))).lines()
    assert line.count("item-") == NAMES_SHOWN and "3 more" in line


@pytest.mark.parametrize("words, said", [((10, 14), "4 words longer"), ((10, 9), "1 word shorter"), ((10, 10), "as long as")])
def test_the_title_says_how_the_bank_moved(words, said):
    assert said in title(words)


def test_a_document_deleted_and_saved_again_within_a_run_was_updated(run):
    run('save_memo("Wine List", "ordering wine", """Barolo""")')
    changes = run('delete_memo("wine-list")\nsave_memo("Wine List", "ordering wine", """Barbera""")')
    assert changes.lines() == ["Memos: wine-list updated"]


def test_a_document_added_and_removed_within_a_run_is_not_named(run):
    assert run('save_memo("Ski Trip", "the trip", """flight 07:10""")\ndelete_memo("ski-trip")').lines() == []


def test_the_same_name_in_two_parts_is_two_documents(run):
    run('save_watch("shop", "order placed")')
    changes = run('save_memo("shop", "buying there", """card on file""")\ndelete_watch("shop", "delivered")')
    assert changes.lines() == ["Memos: shop added", "Watch list: shop removed"]


def test_a_refused_replacement_names_nothing_and_the_note_after_it_does(run):
    run('save_procedure("checkout", "paying", """open the cart""")')
    changes = run('save_procedure("checkout", "paying", """another text""")\nprocedure_note("checkout", "log in first")')
    named, refused = changes.lines()
    assert named == "Procedures: checkout updated" and refused.endswith(": 1")


@pytest.fixture
def board(monkeypatch):
    """Tips go to a registered group that records what it is sent; `board.config` switches them on or off."""
    from assistant.Destinations import Destination, KIND_GROUP
    sent = []
    curator_mod.Destinations.register(Destination("Marcus & Alice board", KIND_GROUP,
                                                  send=lambda text: sent.append(text) or True))

    def configure(destination):
        config = Mock()
        config.get.side_effect = lambda key, default=None: destination if key == curator_mod.TIPS_KEY else default
        monkeypatch.setattr(curator_mod.ConfigManager, "get_instance", lambda: config)
    sent_to = Mock(sent=sent, config=configure)
    yield sent_to
    curator_mod.Destinations.clear()


def test_a_posted_tip_is_counted_and_one_skipped_with_tips_off_is_nothing(run, board):
    tip = 'post_message("Marcus & Alice board", "Tip from Marcus\'s Keep: skip the guest checkout")'
    board.config("Marcus & Alice board")
    posted = run(tip + "\n" + tip.replace("skip", "use"))
    assert len(board.sent) == 2
    line, = posted.lines()
    assert line.endswith(": 2") and (posted.tips, posted.refused) == (2, 0)
    board.config("")
    assert run(tip).lines() == [] and len(board.sent) == 2


def test_a_spans_row_names_each_document_once_by_what_became_of_it_over_all_chunks(tmp_path):
    """The seam from `run_span` through each chunk's real command run into the one history row."""
    curator = LongTermMemoryCurator(llm=Mock(), test_mode=True, memory_file_path=str(tmp_path / "bank.md"),
                                    watchlist_dir=tmp_path / "watchlist", procedures_dir=tmp_path / "procedures",
                                    memos_dir=tmp_path / "memos")
    blocks = iter(['save_watch("parcel", "ordered")\nsave_watch("plumber", "asked")',
                   'save_watch("parcel", "shipped")\nsave_memo("Wine List", "ordering wine", """Barolo""")',
                   'delete_watch("plumber", "came")\ndelete_memo("ghost")'])
    banks = iter([("one two three four", "one two"), ("one two", "one"), ("one", "one two three four five six")])

    def curate(period_start, period_end, more_follow=False):
        old, new = next(banks)
        return new, {'interaction_count': 2, 'new_memory_size': len(new), 'commands': next(blocks), 'old_memory': old,
                     'period_start': period_start.isoformat(timespec='minutes'),
                     'period_end': period_end.isoformat(timespec='minutes')}
    history = Mock()
    with patch.object(curator, "curate_memory", side_effect=curate), patch.object(curator, "save_memory"), \
            patch.object(LongTermMemoryCurator, "save_debug_log"):
        summary = LongTermMemoryCurator.run_span(date(2026, 8, 1), date(2026, 8, 10), curator=curator, history=history)
    assert summary['curated'] == 3
    (_, row, _), = (c.args for c in history.add_context_message.call_args_list)
    title, *lines = row.split("\n")
    assert "2 words longer" in title                     # four words before the first chunk, six after the last
    assert "Memory bank: 4 → 6 words" in lines
    assert "Memos: wine-list added" in lines and "Watch list: parcel added" in lines
    assert "plumber" not in row and "ghost" not in row   # came and went; never there
    assert sum(line.endswith(": 1") for line in lines) == 1     # the delete of a memo that was never there
    assert "6 interactions" in lines[-1]
