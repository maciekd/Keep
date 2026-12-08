"""The sweep's re-description of a photo with newly named faces, run from the feed into a real
PhotoProcessor with one backend per tier: which model is asked is the whole point of the pass."""
from unittest.mock import patch

import pytest

from assistant.llm.AbstractLLM import LLMUnavailable
from integrations.photos import PhotoProcessor as module
from tests.unit.integrations.photos.test_photos_integration import (
    PI, REPLY, TestPhotoProcessorIndexingLlm as _Tiers, TestPhotosFeed as _Feed)

CURSOR = "750000000.0"
HORIZON = 1_600_000_000.0


@pytest.fixture
def feed():
    """(integration, processor, live backend, backfill backend): the feed open on a real
    processor that prepares every still without the library and stores nothing."""
    from integrations.photos.PhotosIntegration import PhotosIntegration
    PhotosIntegration.reset_instance()
    processor, live, backfill = _Tiers()._two_backends()
    for llm in (live, backfill):
        llm.out_of_credits.return_value = False
    with patch.object(processor, 'remove_hidden_assets', return_value=0):   # reads the Mac's own library
        integration, _ = _Feed._opened(processor)

    def prepared(row, db):
        return module._PreparedPhoto(row=row, jpeg=row["uuid"].encode(), photo_type="photo", albums="",
                                     persons="Frances", location_text="Home", user_message="photo",
                                     started=0.0), False

    with patch.object(processor, '_prepare_photo', side_effect=prepared), \
         patch.object(module.PhotoProcessor, '_read_memory', return_value=""), \
         patch.object(processor, '_store_analysis', return_value=1), \
         patch.object(processor, 'sweep_kinds', return_value=(0,)), \
         patch('common.FloxyDatabase.FloxyDatabase.get_instance') as db:
        db.return_value.photo_exists.side_effect = lambda guid: "NAMED" in guid   # only those have a row
        db.return_value.get_photo_description.return_value = "Frances by the barn"
        yield integration, processor, live, backfill
    PhotosIntegration.reset_instance()


def _renamed(uuid):
    return {**_Tiers._still(uuid), "redescribe": True}


def _sweep_renamed(integration, processor, rows, total=None):
    with patch.object(processor, 'count_unindexed_photos', return_value=0), \
         patch.object(processor, 'assets_with_new_names', return_value=(rows, total or len(rows))):
        return integration.sweep(HORIZON, CURSOR)


@pytest.mark.unit
@pytest.mark.parametrize("batch_api", [False, True])
def test_a_newly_named_face_is_described_by_the_indexing_tier_and_never_through_the_batch_api(feed, batch_api):
    integration, processor, live, backfill = feed
    with patch.object(module.PhotoProcessor, '_batch_enabled', return_value=batch_api):
        batch = _sweep_renamed(integration, processor, [_renamed("NAMED-1"), _renamed("NAMED-2")])
    assert live.think.call_count == 2 and backfill.think.call_count == 0
    live.think_batched_with_images.assert_not_called()
    backfill.think_batched_with_images.assert_not_called()
    assert batch.exhausted is True and batch.cursor == CURSOR


@pytest.mark.unit
def test_the_same_sweep_still_sends_an_unindexed_asset_to_the_backfill_tier(feed):
    """The pass decides, not the sweep: what has no index row behind the cursor is backlog."""
    integration, processor, live, backfill = feed
    with patch.object(module.PhotoProcessor, '_batch_enabled', return_value=False), \
         patch.object(processor, 'count_unindexed_photos', side_effect=[1, 0]), \
         patch.object(processor, 'unindexed_between', return_value=[_Tiers._still("OLD-1")]), \
         patch.object(processor, 'assets_with_new_names') as renamed:
        integration.sweep(HORIZON, CURSOR)
    assert backfill.think.call_count == 1 and live.think.call_count == 0
    renamed.assert_not_called()


@pytest.mark.unit
def test_a_renamed_asset_waiting_for_icloud_is_retried_on_the_indexing_tier(feed):
    integration, processor, live, backfill = feed
    with patch.object(processor, '_prepare_photo', return_value=(None, True)):
        _sweep_renamed(integration, processor, [_renamed("NAMED-1")])
    assert "NAMED-1" in processor._pending_icloud and live.think.call_count == 0
    processor._retry_icloud_pending()
    assert live.think.call_count == 1 and backfill.think.call_count == 0
    assert "NAMED-1" not in processor._pending_icloud


@pytest.mark.unit
def test_an_asset_the_indexing_backend_refuses_is_offered_again_and_the_one_it_took_is_not(feed):
    """The refusal now comes from the live backend, and the outage it marked may be over by the
    end of the batch: the row's own verdict is what puts it back among the renamed."""
    integration, processor, live, backfill = feed
    def answer(images, **_):
        if images == [b"NAMED-2"]:
            raise LLMUnavailable("rate limited (429)")
        return REPLY

    live.think.side_effect = answer
    processor._renamed_tried = {"G-NAMED-1", "G-NAMED-2"}   # as assets_with_new_names leaves it
    with patch(f'{PI}.PhotosIntegration._provider_refused') as refused:
        batch = _sweep_renamed(integration, processor, [_renamed("NAMED-1"), _renamed("NAMED-2")], total=9)
    assert processor._renamed_tried == {"G-NAMED-1"}
    assert backfill.think.call_count == 0
    refused.assert_called_once()
    assert batch.exhausted is True, "a refusing backend ends the sweep, however many are waiting"

