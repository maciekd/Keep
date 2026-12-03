"""A spoken sentence reaches the server as one request per partial transcript, each superseding the one before.
What the dialog manager hands Claude for each of them must cache the same bytes: an entry that ends on a partial
is one no later request reads, and every partial then writes the whole window again."""
from unittest.mock import patch

import pytest

from .test_dialog_manager import make_dialog_manager

PARTIALS = ["Marcus (09:18, VoiceToVoice): Turn", "Marcus (09:18, VoiceToVoice): Turn off",
            "Marcus (09:18, VoiceToVoice): Turn off the music"]
ANSWERED = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "Marcus (08:55, VoiceToVoice): is the garage door closed?"},
    {"role": "assistant", "content": "It is closed."},
]
# The history can end on a user row — a command result the reply to which was cut, a system event:
# the spoken turn is then merged into that row instead of standing after it.
ENDS_ON_A_USER_ROW = ANSWERED + [
    {"role": "user", "content": "Charlotte (09:02, VoiceToVoice): and the porch light?"},
    {"role": "assistant", "content": 'light_state("porch")'},
    {"role": "user", "content": "result: \non"},
]


def cached_prefix(monkeypatch, history, turn, volatile_tail):
    """The messages of the Claude request up to its history breakpoint — what the request writes to the cache
    and the next one can read — for `turn` sent through a dialog manager over `history`."""
    from assistant.llm.ClaudeLLM import ClaudeLLM
    dm, _ = make_dialog_manager(monkeypatch, ["ok"])
    dm.messages = [dict(message) for message in history]
    dm.reply_to_llm = turn
    dm.byte_prefix_tail = True
    dm.volatile_tail = volatile_tail
    list(dm.stream_llm_response())
    with patch('assistant.llm.ClaudeLLM.config') as config:
        config.get_api_key.return_value = "k"
        sent = ClaudeLLM("claude-fable-5-2")._build_api_params(
            dm.ai.observed_messages, thinking=False, stream=True, volatile_tail=dm.ai.observed_volatile_tail)['messages']
    marked = [i for i, message in enumerate(sent)
              if isinstance(message['content'], list) and any('cache_control' in block for block in message['content'])]
    assert len(marked) == 1
    return sent[:marked[0] + 1]


@pytest.mark.unit
@pytest.mark.parametrize("history", [ANSWERED, ENDS_ON_A_USER_ROW], ids=["answered", "ends on a user row"])
def test_every_partial_of_a_spoken_sentence_caches_the_same_bytes(monkeypatch, history):
    prefixes = [cached_prefix(monkeypatch, history, partial, volatile_tail=1) for partial in PARTIALS]

    assert prefixes[0] == prefixes[1] == prefixes[2]
    assert "Turn" not in str(prefixes[0])
    # The breakpoint stays as late as it can: on the last reply of the history, not further back.
    assert prefixes[0][-1]['role'] == "assistant"
    assert prefixes[0][-1]['content'][-1]['text'] == [m for m in history if m['role'] == "assistant"][-1]['content']


@pytest.mark.unit
def test_a_typed_turn_is_cached_with_the_history_since_the_next_request_repeats_it(monkeypatch):
    """Why the volatile tail is the voice channel's alone: a typed turn stands in the next request as it was
    sent, so the entry ends on it — treated as a partial, it would go out uncached and be written a request later."""
    prefix = cached_prefix(monkeypatch, ANSWERED, "Marcus (09:18, Telegram): Turn off the music", volatile_tail=0)

    assert prefix[-1]['role'] == "user"
    assert prefix[-1]['content'][-1]['text'].endswith("Turn off the music")
