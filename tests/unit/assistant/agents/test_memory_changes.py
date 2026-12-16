"""What a curation's row says became of the memos, the procedures and the watch list."""
import pytest
from unittest.mock import Mock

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
