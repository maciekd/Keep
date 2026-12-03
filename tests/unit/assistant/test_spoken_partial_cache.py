"""A spoken sentence reaches the server as one request per partial transcript, each superseding the one before.
What the dialog manager hands Claude for each of them must cache the same bytes: an entry that ends on a partial
is one no later request reads, and every partial then writes the whole window again."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from .test_dialog_manager import make_dialog_manager

# Each partial with the clock note its request puts in front of it; the minute turns before the last one.
PARTIALS = [("(Current time: 09:18, Thursday, 2026-12-03)", "Marcus (09:18, VoiceToVoice): Turn"),
            ("(Current time: 09:18, Thursday, 2026-12-03)", "Marcus (09:18, VoiceToVoice): Turn off"),
            ("(Current time: 09:19, Thursday, 2026-12-03)", "Marcus (09:19, VoiceToVoice): Turn off the music")]
ANSWERED = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "Marcus (08:55, VoiceToVoice): is the garage door closed?"},
    {"role": "assistant", "content": "It is closed."},
]
# The history can end on a user row — the toolkit preloads, a command result the reply to which was cut, a
# system event: the spoken turn is then merged into that row instead of standing after it.
ENDS_ON_A_USER_ROW = ANSWERED + [
    {"role": "user", "content": "Charlotte (09:02, VoiceToVoice): and the porch light?"},
    {"role": "assistant", "content": 'light_state("porch")'},
    {"role": "user", "content": "result: \non"},
]


def cached_prefix(monkeypatch, history, note, turn, volatile_tail):
    """The text of the Claude request up to its history breakpoint, message by message — what the request
    writes to the cache and the next one can read — for `turn` sent behind `note` over `history`, the way
    the request processor and the dialog manager put the two onto the history's messages."""
    from assistant.RequestProcessor import RequestProcessor
    from assistant.llm.ClaudeLLM import ClaudeLLM
    from assistant.prompt.MessageHistory import MessageHistory
    dm, _ = make_dialog_manager(monkeypatch, ["ok"])
    dm.messages = [dict(message) for message in history]
    MessageHistory.append_user_turn(dm.messages, note)
    dm.reply_to_llm = turn
    dm.byte_prefix_tail = True
    dm.volatile_tail = volatile_tail
    dm.stable_head = RequestProcessor._stable_head(SimpleNamespace(dialog_manager=dm, time_note=note), dm.messages)
    list(dm.stream_llm_response())
    with patch('assistant.llm.ClaudeLLM.config') as config:
        config.get_api_key.return_value = "k"
        sent = ClaudeLLM("claude-fable-5-2")._build_api_params(
            dm.ai.observed_messages, thinking=False, stream=True, volatile_tail=dm.ai.observed_volatile_tail,
            stable_head=dm.ai.observed_stable_head)['messages']
    prefix = []
    for message in sent:
        blocks = message['content'] if isinstance(message['content'], list) else [{"text": message['content']}]
        cached = next((i for i, block in enumerate(blocks) if 'cache_control' in block), None)
        text = "".join(block['text'] for block in (blocks if cached is None else blocks[:cached + 1]))
        prefix.append((message['role'], text))
        if cached is not None:
            return prefix
    raise AssertionError("the request carries no history breakpoint")


@pytest.mark.unit
@pytest.mark.parametrize("history", [ANSWERED, ENDS_ON_A_USER_ROW], ids=["answered", "ends on a user row"])
def test_every_partial_of_a_spoken_sentence_caches_the_same_bytes(monkeypatch, history):
    prefixes = [cached_prefix(monkeypatch, history, note, partial, volatile_tail=1) for note, partial in PARTIALS]

    assert prefixes[0] == prefixes[1] == prefixes[2]
    assert "Turn" not in str(prefixes[0]) and "Current time" not in str(prefixes[0])
    # The breakpoint stays as late as it can: the whole history is cached, its rows after the last reply too.
    assert prefixes[0] == [(message['role'], message['content']) for message in history[1:]]


@pytest.mark.unit
def test_a_typed_turn_is_cached_with_the_history_since_the_next_request_repeats_it(monkeypatch):
    """Why the volatile tail is the voice channel's alone: a typed turn stands in the next request as it was
    sent, so the entry ends on it — treated as a partial, it would go out uncached and be written a request later."""
    prefix = cached_prefix(monkeypatch, ENDS_ON_A_USER_ROW, "(Current time: 09:18, Thursday, 2026-12-03)",
                           "Marcus (09:18, Telegram): Turn off the music", volatile_tail=0)

    assert prefix[-1][0] == "user"
    assert prefix[-1][1].endswith("Turn off the music")
