"""The converter behind the README's animation (docs/chatgif/convert.py): a phone's HDR screen
recording has to come out in the app's own colours, and what stands still in it has to stay still."""
import importlib.util

import numpy as np
import pytest

from common.Paths import REPO_DIR


@pytest.fixture(scope="module")
def convert():
    spec = importlib.util.spec_from_file_location("chatgif_convert", REPO_DIR / "docs" / "chatgif" / "convert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pq_code(nits: float) -> int:
    """The 16-bit code SMPTE ST 2084 gives a brightness: the curve's forward direction."""
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    power = (nits / 10000) ** m1
    return round(((c1 + c2 * power) / (1 + c3 * power)) ** m2 * 65535)


def test_the_app_s_white_is_white_and_half_its_light_is_srgb_s_middle(convert):
    to_linear, to_srgb = convert._pq_to_linear(), convert._linear_to_srgb()

    def byte(nits):
        return int(to_srgb[round(min(float(to_linear[pq_code(nits)]), 1) * 65535)])

    assert byte(0) == 0
    assert byte(convert.SDR_WHITE_NITS) == 255
    assert byte(convert.SDR_WHITE_NITS / 2) == 188      # sRGB's byte for half the light
    assert byte(1000) == 255        # brighter than the app's white: clipped, not wrapped


def test_a_grey_stays_grey_from_the_recording_s_gamut_to_srgb_s(convert):
    assert np.allclose(convert.BT2020_TO_BT709 @ np.ones(3), 1, atol=1e-3)


def test_what_is_held_still_is_more_than_the_encoder_leaves_alone(convert):
    """libwebp skips a pixel within its quality's distance of the frame before; a change let
    through here must be one it encodes, at every quality."""
    for quality in range(0, 101, 5):
        root = (quality / 100) ** 0.5
        assert convert.still(quality) > 31 * (1 - root) + root


def test_a_pixel_stays_as_drawn_until_it_has_moved_and_a_still_frame_is_the_one_before(convert, tmp_path, monkeypatch):
    from PIL import Image

    def frame(value, corner=None):
        picture = np.full((4, 6, 3), value, dtype=np.uint8)
        if corner is not None:
            picture[0, 0] = corner
        return picture

    clip = [frame(100), frame(103), frame(104, corner=200), frame(105, corner=200)]
    monkeypatch.setattr(convert, "probe", lambda path: {"width": 6, "height": 4})
    monkeypatch.setattr(convert, "frames", lambda path, width, height, fps, crop: iter(clip))

    kept = convert.collect([tmp_path / "clip.mp4"], width=6, fps=20, folder=tmp_path, still=6)

    assert [milliseconds for _, milliseconds in kept] == [100, 100]     # four frames of 50 ms, two drawn
    second = np.asarray(Image.open(kept[1][0]))
    assert tuple(second[0, 0]) == (200, 200, 200)       # what moved is drawn
    assert tuple(second[2, 3]) == (100, 100, 100)       # what drifted by 4 is as first drawn


def test_a_cropped_clip_keeps_the_shape_of_what_is_kept(convert, monkeypatch):
    monkeypatch.setattr(convert, "probe", lambda path: {"width": 2000, "height": 1000})

    assert convert.height_for("clip.mov", 500, "") == 250
    assert convert.height_for("clip.mov", 500, "1000:1000:0:0") == 500
