#!/usr/bin/env python3
"""Prepare local evidence; performs no content classification or transcription."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys


def run(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def stamp(seconds):
    millis = round(seconds * 1000)
    return f"{millis // 60000:02d}:{millis // 1000 % 60:02d}.{millis % 1000:03d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--audio", action="store_true")
    args = parser.parse_args()
    source, output = args.video.expanduser().resolve(), args.out.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Input file not found: {source}")
    if output.exists():
        parser.error("Output path already exists; choose a new version to avoid overwriting.")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            parser.error(f"Required tool is unavailable: {tool}")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    if args.interval > 0.5:
        parser.error("Sampling interval must be <= 0.5 seconds; split consecutive ranges instead of widening the interval")
    if not math.isfinite(args.start) or args.start < 0 or args.max_frames < 1:
        parser.error("--start must be finite and nonnegative; --max-frames must be positive")
    if args.end is not None and not math.isfinite(args.end):
        parser.error("--end must be finite")

    probe = json.loads(run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)
    ]))
    videos = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    audios = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    if not videos:
        parser.error("No usable video stream found")
    duration = number(probe.get("format", {}).get("duration"))
    if duration is None:
        duration = number(videos[0].get("duration"))
    if duration is None or duration <= 0:
        parser.error("Cannot establish positive finite duration; no output created")
    end = duration if args.end is None else args.end
    if not args.start < end <= duration:
        parser.error(f"Range must satisfy 0 <= start < end <= duration ({duration})")
    count = math.ceil((end - args.start) / args.interval)
    if count > args.max_frames:
        parser.error(f"Requested {count} samples exceeds {args.max_frames}; split into consecutive ranges or increase --max-frames; retain the required sampling interval")
    times = [args.start + n * args.interval for n in range(count)]
    times = [t for t in times if t < end]

    # Resolve optional imaging dependency before creating any output.
    from PIL import Image, ImageDraw, ImageOps

    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    manifest = {
        "status": "preparing", "input": str(source), "duration_seconds": duration,
        "range_start_seconds": args.start, "range_end_seconds": end,
        "interval_seconds": args.interval, "expected_sample_count": len(times),
        "video_stream_index": videos[0]["index"], "audio_stream_count": len(audios),
        "streams": probe["streams"], "frames": [], "contact_sheets": [],
        "frame_resolution_note": "PNG frames preserve decoded source dimensions; no downscaling.",
        "audio": [], "warnings": [],
        "coverage": "Sampled frames only; no playback, transcription, OCR or content review performed.",
        "time_note": "Requested seek times relative to input timeline; not verified event boundaries or exact decoded-frame PTS.",
    }

    def save():
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for index, timestamp in enumerate(times, 1):
            relative = f"frames/frame_{index:04d}_{timestamp:010.3f}s.png"
            run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-ss", f"{timestamp:.9f}",
                 "-i", str(source), "-map", f"0:{videos[0]['index']}", "-frames:v", "1",
                 str(output / relative)])
            if not (output / relative).is_file() or not (output / relative).stat().st_size:
                raise RuntimeError(f"No decoded frame at requested time {timestamp}; range may exceed video content")
            manifest["frames"].append({"requested_seconds": timestamp,
                                       "requested_timecode": stamp(timestamp), "file": relative})
        for offset in range(0, len(manifest["frames"]), 24):
            batch = manifest["frames"][offset:offset + 24]
            rows = math.ceil(len(batch) / 4)
            sheet = Image.new("RGB", (4 * 336, rows * 218), "#181818")
            draw = ImageDraw.Draw(sheet)
            for position, item in enumerate(batch):
                x, y = (position % 4) * 336, (position // 4) * 218
                with Image.open(output / item["file"]) as frame:
                    thumb = ImageOps.contain(frame.convert("RGB"), (320, 180))
                sheet.paste(thumb, (x + 8 + (320 - thumb.width) // 2, y + 8))
                draw.text((x + 8, y + 190), item["requested_timecode"], fill="white")
            name = f"contact_sheet_{offset // 24 + 1:03d}.jpg"
            sheet.save(output / name, quality=90)
            manifest["contact_sheets"].append(name)
        if args.audio:
            if not audios:
                manifest["warnings"].append("Audio extraction requested but no audio stream exists.")
            for stream in audios:
                name = f"audio_stream_{stream['index']}.wav"
                run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-ss", str(args.start),
                     "-i", str(source), "-t", str(end - args.start), "-map", f"0:{stream['index']}",
                     "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output / name)])
                manifest["audio"].append({"file": name, "source_stream_index": stream["index"],
                                          "time_offset_seconds": args.start,
                                          "note": "Mono 16kHz analysis copy; use original for final audio-quality judgments."})
        manifest["status"] = "prepared"
        save()
    except Exception as exc:
        manifest["status"] = "incomplete"
        manifest["warnings"].append(str(exc))
        save()
        raise
    print(json.dumps({"manifest": str(output / "manifest.json"), "samples": len(times),
                      "status": manifest["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, RuntimeError, ImportError) as exc:
        print(getattr(exc, "stderr", None) or str(exc), file=sys.stderr)
        sys.exit(1)
