#!/usr/bin/env python3
"""Turns screen recordings of Keep into what the README shows: the clips one after another as
one animated WebP — an image a browser plays by itself, in full colour — or, with an `.mp4` to
write, as one H.264 video, which GitHub shows with a play button.

    python docs/chatgif/convert.py part1.mp4 part2.mp4 part3.mp4 --out docs/images/app_interface.webp
    python docs/chatgif/convert.py part1.mp4 part2.mp4 part3.mp4 --out docs/chatgif/out/app_interface.mp4

An iPhone records its screen in HDR (HEVC, PQ), which read as it is comes out grey: such a clip is
brought to sRGB here, with the 100 nits iOS draws an app's white at as white. In a WebP a pixel
that has hardly moved since it was last drawn stays as drawn (`still`), and a frame in which
nothing moved is the one before, shown longer. Needs `brew install ffmpeg webp`.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Where a screen recording has the white of what the app draws: measured, the app's ground comes
# out as the colour its Palette names.
SDR_WHITE_NITS = 100.0
BT2020_TO_BT709 = np.array([[1.6605, -0.5876, -0.0728],
                            [-0.1246, 1.1329, -0.0083],
                            [-0.0182, -0.1006, 1.1187]], dtype=np.float32)


def _pq_to_linear() -> np.ndarray:
    """Every 16-bit PQ code as light, 1.0 being the app's white (SMPTE ST 2084)."""
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    power = np.power(np.arange(65536) / 65535, 1 / m2)
    nits = 10000 * np.power(np.maximum(power - c1, 0) / (c2 - c3 * power), 1 / m1)
    return (nits / SDR_WHITE_NITS).astype(np.float32)


def _linear_to_srgb() -> np.ndarray:
    """Light from 0 to 1 in 65536 steps as an sRGB byte."""
    light = np.arange(65536) / 65535
    curve = np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.power(light, 1 / 2.4) - 0.055)
    return np.round(curve * 255).astype(np.uint8)


def still(quality: int) -> int:
    """How far a pixel may be from what was last drawn of it and stay as drawn. libwebp's lossy
    animation leaves a pixel alone while it is within a quality's distance of the *frame before*
    (its QualityToMaxDiff), so a slow change — the glass of the composer, a fade — is never
    drawn and stands as streaks. Held still here against what was *drawn*, at one more than that
    distance, every change that reaches the encoder is one it encodes. Measured at quality 75:
    streaks at 3, none at 6."""
    root = (quality / 100) ** 0.5
    return round(31 * (1 - root) + root) + 1


def probe(path: Path) -> dict:
    """The size and the transfer function of a clip's picture."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,color_transfer", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["streams"][0]


def height_for(clip: Path, width: int, crop: str) -> int:
    """The even height the clip's picture — the part of it *crop* keeps — has at *width*."""
    picture = probe(clip)
    wide, high = (int(n) for n in crop.split(":")[:2]) if crop else (picture["width"], picture["height"])
    return round(high * width / wide / 2) * 2


def frames(path: Path, width: int, height: int, fps: int, crop: str = ""):
    """The clip's frames at *fps*, each a height × width × 3 array of sRGB bytes. *crop* is the
    part of the recording to keep, as ffmpeg's crop filter takes it (w:h:x:y)."""
    hdr = probe(path).get("color_transfer") == "smpte2084"
    pixel_format, depth = ("rgb48le", "<u2") if hdr else ("rgb24", "u1")
    size = width * height * 3 * np.dtype(depth).itemsize
    decoder = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                                (f"crop={crop}," if crop else "") + f"fps={fps},scale={width}:{height}:flags=lanczos",
                                "-pix_fmt", pixel_format,
                                "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    to_linear, to_srgb = (_pq_to_linear(), _linear_to_srgb()) if hdr else (None, None)
    while len(raw := decoder.stdout.read(size)) == size:
        frame = np.frombuffer(raw, dtype=depth).reshape(height, width, 3)
        if hdr:
            light = np.clip(to_linear[frame] @ BT2020_TO_BT709.T, 0, 1)
            frame = to_srgb[np.round(light * 65535).astype(np.uint16)]
        yield frame
    if decoder.wait():
        sys.exit(f"ffmpeg could not read {path}")


def collect(clips: list[Path], width: int, fps: int, folder: Path, still: int, crop: str = "") -> list[tuple[Path, int]]:
    """Every clip's frames as PNG files with the milliseconds each one stays."""
    height = height_for(clips[0], width, crop)
    kept: list[tuple[Path, int]] = []
    last, total, started = None, 0, time.time()
    for clip in clips:
        for frame in frames(clip, width, height, fps, crop):
            total += 1
            if last is not None:
                moved = np.abs(frame.astype(np.int16) - last).max(axis=2) > still
                if not moved.any():
                    kept[-1] = (kept[-1][0], kept[-1][1] + round(1000 / fps))
                    continue
                frame = np.where(moved[..., None], frame, last).astype(np.uint8)
            path = folder / f"f{len(kept):05d}.png"
            Image.fromarray(frame).save(path, compress_level=1)
            kept.append((path, round(1000 / fps)))
            last = frame.astype(np.int16)
        print(f"  {clip.name}: {total} frames so far, {len(kept)} kept ({time.time() - started:.0f}s)")
    print(f"{total / fps:.1f}s at {fps} fps, {width}x{height}: something moves in {len(kept)} of {total} frames")
    return kept


def encode_mp4(clips: list[Path], width: int, fps: int, quality: int, out: Path, crop: str = "") -> None:
    """The clips as one H.264 video any browser plays, its colours tagged as the sRGB they are."""
    height = height_for(clips[0], width, crop)
    encoder = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                "-c:v", "libx264", "-preset", "slow", "-crf", str(quality),
                                "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    total = 0
    for clip in clips:
        for frame in frames(clip, width, height, fps, crop):
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            total += 1
    encoder.stdin.close()
    if encoder.wait():
        sys.exit(f"ffmpeg could not write {out}")
    print(f"{total / fps:.1f}s at {fps} fps, {width}x{height}")


def encode_webp(kept: list[tuple[Path, int]], out: Path, quality: int, fps: int, folder: Path) -> None:
    # The arguments go in a file: there is one frame option and one name per frame.
    # Method 4: the slower ones and -min_size take forty times as long for a file 0.2 % smaller.
    # A whole frame about once a second: between two of them libwebp redraws only what changed in
    # the recording, so what its own compression smeared beside a picture stays where the picture
    # scrolled past — trails on a terminal's black.
    arguments = ["-kmin", str(max(1, fps // 2)), "-kmax", str(fps),
                 "-loop", "0", "-lossy", "-q", str(quality), "-m", "4"]
    for path, milliseconds in kept:
        arguments += ["-d", str(milliseconds), str(path)]
    arguments += ["-o", str(out)]
    listing = folder / "frames.txt"
    listing.write_text("\n".join(arguments) + "\n")
    subprocess.run(["img2webp", str(listing)], check=True, stdout=subprocess.DEVNULL)


def encode_gif(kept: list[tuple[Path, int]], out: Path, folder: Path) -> None:
    lines = ["ffconcat version 1.0"]
    for path, milliseconds in kept:
        lines += [f"file '{path}'", f"duration {milliseconds / 1000:.3f}"]
    lines.append(f"file '{kept[-1][0]}'")   # the concat demuxer needs the last frame repeated to honour its duration
    listing = folder / "frames.ffconcat"
    listing.write_text("\n".join(lines) + "\n")
    filters = ("[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-lavfi", filters, "-loop", "0", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", type=Path, nargs="+", help="the recordings, in the order they play")
    ap.add_argument("--out", type=Path, required=True, help="the .webp or the .mp4 to write")
    ap.add_argument("--width", type=int, help="px (a .webp: 600, twice what the README shows it at; an .mp4: 720)")
    ap.add_argument("--fps", type=int, help="a .webp: 20; an .mp4: 30")
    ap.add_argument("--quality", type=int, help="a .webp: 0-100, 75; an .mp4: x264's crf, 20 — lower is better")
    ap.add_argument("--crop", default="", help="the part of the recording to keep, in its own pixels: w:h:x:y")
    ap.add_argument("--gif", action="store_true", help="also write a .gif beside a .webp")
    args = ap.parse_args()

    video = args.out.suffix == ".mp4"
    width, fps, quality = (args.width or (720 if video else 600), args.fps or (30 if video else 20),
                           args.quality or (20 if video else 75))
    for tool in ("ffmpeg", "ffprobe") + (() if video else ("img2webp",)):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found (brew install ffmpeg webp)")
    started = time.time()
    if video:
        encode_mp4(args.clips, width - width % 2, fps, quality, args.out, args.crop)
        print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f}s)")
        return
    with tempfile.TemporaryDirectory(prefix="chatgif-") as scratch:
        folder = Path(scratch)
        kept = collect(args.clips, width, fps, folder, still(quality), args.crop)
        started = time.time()
        encode_webp(kept, args.out, quality, fps, folder)
        print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f}s)")
        if args.gif:
            gif = args.out.with_suffix(".gif")
            encode_gif(kept, gif, folder)
            print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
