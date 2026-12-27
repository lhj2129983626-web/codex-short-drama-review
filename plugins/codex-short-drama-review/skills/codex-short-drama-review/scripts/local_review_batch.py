#!/usr/bin/env python3
"""Run sequential local audio/frame review through one loaded MLX model."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

AUDIO_CHUNK_SECONDS = 20
MAX_IMAGES_PER_CALL = 14


def run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Command failed: {command[0]}")
    return result.stdout.strip()


def timecode(seconds: float) -> str:
    millis = round(seconds * 1000)
    return f"{millis // 60000:02d}:{millis // 1000 % 60:02d}.{millis % 1000:03d}"


def make_detail_crops(image_path: Path, output_dir: Path, prefix: str) -> list[tuple[str, Path]]:
    """Save overlapping, full-resolution tiles for focused visual inspection."""
    from PIL import Image

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        tile_width = max(1, min(width, round(width * 0.50)))
        tile_height = max(1, min(height, round(height * 0.50)))
        x_positions = list(dict.fromkeys((0, round((width - tile_width) / 2), width - tile_width)))
        y_positions = list(dict.fromkeys((0, round((height - tile_height) / 2), height - tile_height)))
        y_names = ("top", "middle", "bottom")
        x_names = ("left", "center", "right")
        crops = []
        for y_index, y in enumerate(y_positions):
            for x_index, x in enumerate(x_positions):
                label = f"{y_names[y_index]}-{x_names[x_index]}"
                path = output_dir / f"{prefix}_{label}.png"
                image.crop((x, y, x + tile_width, y + tile_height)).save(path, format="PNG")
                crops.append((label, path))
        return crops


def probe(source: Path) -> dict:
    return json.loads(run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams",
        "-of", "json", str(source),
    ]))


def source_duration(info: dict) -> float:
    values = [info.get("format", {}).get("duration")]
    values.extend(stream.get("duration") for stream in info.get("streams", []))
    parsed = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            parsed.append(number)
    if not parsed:
        raise ValueError("Cannot establish the source duration.")
    return max(parsed)


def load_frame_tasks(manifest_path: Path, source: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "prepared":
        raise ValueError("Frame manifest status must be 'prepared'.")
    if manifest.get("frame_resolution_note") != "PNG frames preserve decoded source dimensions; no downscaling.":
        raise ValueError("Re-extract this manifest with the updated full-resolution frame tool.")
    if Path(manifest.get("input", "")).expanduser().resolve() != source.resolve():
        raise ValueError("Frame manifest belongs to a different source video.")
    interval = float(manifest.get("interval_seconds", 0))
    if not math.isfinite(interval) or not 0 < interval <= 0.5:
        raise ValueError("Frame interval must be positive and no greater than 0.5 seconds.")

    frames = manifest.get("frames", [])
    expected_count = int(manifest.get("expected_sample_count", -1))
    if not frames or len(frames) != expected_count:
        raise ValueError(
            f"Frame count mismatch: manifest expects {expected_count}, found {len(frames)}."
        )
    normalized = []
    for item in frames:
        timestamp = float(item["requested_seconds"])
        path = (manifest_path.parent / item["file"]).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty sampled frame: {path}")
        normalized.append({
            "time": timestamp,
            "timecode": item.get("requested_timecode", timecode(timestamp)),
            "path": path,
        })
    normalized.sort(key=lambda frame: frame["time"])
    range_start = float(manifest.get("range_start_seconds", normalized[0]["time"]))
    range_end = float(manifest.get("range_end_seconds", normalized[-1]["time"] + interval))
    if not math.isclose(normalized[0]["time"], range_start, abs_tol=0.002):
        raise ValueError("First sampled frame does not match the manifest range start.")
    if normalized[-1]["time"] >= range_end:
        raise ValueError("Last sampled frame lies outside the manifest range.")
    for previous, current in zip(normalized, normalized[1:]):
        delta = current["time"] - previous["time"]
        if not math.isclose(delta, interval, abs_tol=0.002):
            raise ValueError(
                f"Frame-time gap or duplicate found: {previous['timecode']} to {current['timecode']}."
            )

    tasks = []
    for offset in range(0, len(normalized), MAX_IMAGES_PER_CALL):
        group = normalized[offset:offset + MAX_IMAGES_PER_CALL]
        tasks.append({
            "kind": "frames",
            "start": group[0]["time"],
            "end": group[-1]["time"] + interval,
            "frames": group,
        })
    return tasks


def make_audio_tasks(info: dict) -> list[dict]:
    if not any(stream.get("codec_type") == "audio" for stream in info.get("streams", [])):
        return []
    audio_stream = next(
        stream for stream in info.get("streams", [])
        if stream.get("codec_type") == "audio"
    )
    duration = audio_stream.get("duration") or info.get("format", {}).get("duration")
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = source_duration(info)
    if not math.isfinite(duration) or duration <= 0:
        duration = source_duration(info)
    tasks = []
    start = 0.0
    while start < duration:
        end = min(start + AUDIO_CHUNK_SECONDS, duration)
        tasks.append({"kind": "audio", "start": start, "end": end})
        start = end
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--frames-manifest", type=Path)
    parser.add_argument(
        "--frames-only", action="store_true",
        help="Skip audio chunks and process only the supplied frame manifest.",
    )
    parser.add_argument(
        "--priority-only", action="store_true",
        help="Skip the broad frame scan; run only chest-protrusion and marks passes.",
    )
    parser.add_argument(
        "--runtime", type=Path,
        default=Path.home() / "Library/Caches/short-drama-local-model",
    )
    parser.add_argument("--pause-seconds", type=float, default=1.0)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    manifest_path = args.frames_manifest.expanduser().resolve() if args.frames_manifest else None
    runtime = args.runtime.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Source video not found: {source}")
    if not math.isfinite(args.pause_seconds) or args.pause_seconds < 0:
        parser.error("--pause-seconds must be finite and nonnegative.")
    if args.priority_only and not manifest_path:
        parser.error("--priority-only requires --frames-manifest.")
    python = runtime / "venv/bin/python"
    model_path = runtime / "model"
    if not python.exists() or not model_path.is_dir():
        parser.error(f"Local MLX runtime/model missing under: {runtime}")
    if Path(sys.prefix).resolve() != (runtime / "venv").resolve():
        parser.error(f"Run with the local MLX interpreter: {python}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("ffmpeg and ffprobe must both be available in PATH.")

    try:
        info = probe(source)
        tasks = [] if args.frames_only or args.priority_only else make_audio_tasks(info)
        if manifest_path:
            frame_tasks = load_frame_tasks(manifest_path, source)
            tasks.extend(frame_tasks)
        if not tasks:
            parser.error("No audio stream or frame manifest was supplied.")
    except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
        parser.error(str(exc))

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    try:
        from mlx_vlm import apply_chat_template, generate, load
    except Exception as exc:
        parser.exit(1, f"Cannot initialize local MLX/Metal runtime: {exc}\n")

    print(f"Loading local model once: {model_path}", flush=True)
    try:
        model, processor = load(str(model_path))
    except Exception as exc:
        parser.exit(1, f"Local model load failed: {exc}\n")

    tasks.sort(key=lambda task: (task["start"], task["end"], task["kind"]))
    frame_count = sum(len(task.get("frames", [])) for task in tasks)
    print(
        f"Queued {sum(task['kind'] == 'audio' for task in tasks)} audio chunks, "
        f"{sum(task['kind'] == 'frames' for task in tasks)} frame batches, "
        f"and {frame_count} sampled frames; one request at a time.",
        flush=True,
    )

    priority_failures = []
    with tempfile.TemporaryDirectory(prefix="short-drama-review-") as temporary:
        for index, task in enumerate(tasks, 1):
            start, end = task["start"], task["end"]
            try:
                if task["kind"] == "audio":
                    wav = Path(temporary) / f"audio_{index:05d}.wav"
                    run([
                        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{start:.6f}", "-i", str(source),
                        "-t", f"{end - start:.6f}", "-map", "0:a:0",
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                        str(wav),
                    ])
                    text = (
                        "Transcribe the spoken words in their original language. "
                        "Preserve profanity. Do not infer missing dialogue. "
                        "Mark unclear speech as unclear. Output text only."
                    )
                    prompt = apply_chat_template(
                        processor, model.config, text,
                        num_audios=1, enable_thinking=False,
                    )
                    result = generate(
                        model, processor, prompt, audio=str(wav),
                        temperature=0.0, max_tokens=450, enable_thinking=False,
                    )
                    label = "audio transcript"
                else:
                    frames = task["frames"]
                    timestamps = ", ".join(frame["timecode"] for frame in frames)
                    if args.priority_only:
                        result = None
                        label = f"priority-only frames ({len(frames)})"
                    else:
                        text = (
                            "Review every supplied image in order. The image order and source "
                            "timestamps are: " + timestamps + ". "
                            "Report clearly visible findings with the matching source timestamp; "
                            "mark uncertain observations as candidates for manual confirmation. "
                            "Check clothing transparency and underwear outlines, "
                            "breast exposure and nipple-shaped protrusions through clothing, "
                            "upskirt exposure, sexualized contact or poses, exposed wounds and "
                            "blood, violence against minors, the national emblem of the People's "
                            "Republic of China, product and company logos, vehicle brand logos, "
                            "AI marks in all four corners, subtitles, and screen-keyboard labels. "
                            "Police-identification lettering and license-plate characters are outside the review scope. "
                            "Check subtitle spelling and overlap when visible. Ignore capitalization. "
                            "Do not infer story facts from "
                            "names or settings. If none are visible after checking every image, "
                            "say none."
                        )
                        image_paths = [str(frame["path"]) for frame in frames]
                        prompt = apply_chat_template(
                            processor, model.config, text,
                            num_images=len(image_paths), enable_thinking=False,
                        )
                        result = generate(
                            model, processor, prompt, image=image_paths,
                            temperature=0.0, max_tokens=350, enable_thinking=False,
                        )
                        label = f"ordered frames ({len(frames)})"

                print(
                    f"\n[{index}/{len(tasks)}] {label} "
                    f"{timecode(start)}-{timecode(end)}",
                    flush=True,
                )
                if result is not None:
                    print(getattr(result, "text", str(result)).strip(), flush=True)
                if task["kind"] == "frames" and args.priority_only:
                    for frame_number, frame in enumerate(task["frames"], 1):
                        try:
                            crops = make_detail_crops(
                                frame["path"], Path(temporary), f"detail_{index:05d}_{frame_number:03d}"
                            )
                        except Exception as exc:
                            failure = f"chest_and_marks {frame['timecode']}: crop extraction: {exc}"
                            priority_failures.append(failure)
                            print(f"PRIORITY_SCAN_FAILED {failure}", flush=True)
                            continue
                        crop_labels = ", ".join(name for name, _ in crops)
                        focused_text = (
                            "Perform a focused second-pass inspection for nipple-shaped "
                            "protrusions visible through clothing. These are overlapping, "
                            "full-resolution crops from one source frame at "
                            + frame["timecode"] + "; crop order and regions: " + crop_labels + ". "
                            "Inspect the chest area of every visible female character across "
                            "the crops. Exposed skin or a visible nipple is not required. Look "
                            "for a localized small round or conical point, an isolated fabric "
                            "peak, or fabric visibly lifted or stretched over a localized apex, "
                            "including under opaque clothing. Do not count general breast contour "
                            "or cleavage alone. Distinguish seams, buttons, jewelry, prints, folds, "
                            "highlights, and shadows. Report the source timestamp, crop region, "
                            "person or screen position, and exact visible cue. If a localized "
                            "protrusion is plausible but unclear, mark it as a manual-check "
                            "candidate, not a confirmed violation. If none are visible after "
                            "checking every crop, say none."
                        )
                        try:
                            focused_prompt = apply_chat_template(
                                processor, model.config, focused_text,
                                num_images=len(crops), enable_thinking=False,
                            )
                            focused_result = generate(
                                model, processor, focused_prompt,
                                image=[str(path) for _, path in crops],
                                temperature=0.0, max_tokens=350, enable_thinking=False,
                            )
                        except Exception as exc:
                            failure = f"chest {frame['timecode']}: {exc}"
                            priority_failures.append(failure)
                            print(f"PRIORITY_SCAN_FAILED {failure}", flush=True)
                            focused_result = None
                        if focused_result is not None:
                            print(
                                f"\n[{index}/{len(tasks)}] focused chest-protrusion scan "
                                f"{frame['timecode']} crops={crop_labels}",
                                flush=True,
                            )
                            print(getattr(focused_result, "text", str(focused_result)).strip(), flush=True)
                        marks_text = (
                            "Perform a separate high-priority scan for brands and China's "
                            "national emblem in these overlapping, full-resolution crops from one source "
                            "frame at " + frame["timecode"] + "; crop order and regions: "
                            + crop_labels + ". Inspect every visible object, package, garment, "
                            "vehicle, background and all four frame corners. Look only for "
                            "product and company logos, including vehicle brand logos, exact or "
                            "highly similar brand logo shapes, and the national emblem of the "
                            "People's Republic of China. "
                            "Report each clear or uncertain candidate with source timestamp, crop "
                            "region, screen/object position, and visible identifying features. "
                            "Mark uncertain brand or Chinese national emblem candidates "
                            "for manual verification. If none are visible after checking every "
                            "crop, say none."
                        )
                        try:
                            marks_prompt = apply_chat_template(
                                processor, model.config, marks_text,
                                num_images=len(crops), enable_thinking=False,
                            )
                            marks_result = generate(
                                model, processor, marks_prompt,
                                image=[str(path) for _, path in crops],
                                temperature=0.0, max_tokens=400, enable_thinking=False,
                            )
                        except Exception as exc:
                            failure = f"marks {frame['timecode']}: {exc}"
                            priority_failures.append(failure)
                            print(f"PRIORITY_SCAN_FAILED {failure}", flush=True)
                            marks_result = None
                        if marks_result is not None:
                            print(
                                f"\n[{index}/{len(tasks)}] focused marks scan "
                                f"{frame['timecode']} crops={crop_labels}",
                                flush=True,
                            )
                            print(getattr(marks_result, "text", str(marks_result)).strip(), flush=True)
                        if args.pause_seconds:
                            time.sleep(args.pause_seconds)
            except Exception as exc:
                parser.exit(
                    1,
                    f"\nStopped at {timecode(start)}-{timecode(end)} after "
                    f"{index - 1} completed requests: {exc}\n",
                )
            if args.pause_seconds and index < len(tasks):
                time.sleep(args.pause_seconds)

    if priority_failures:
        parser.exit(
            1,
            "Priority scans had failures; review these frames manually:\n- "
            + "\n- ".join(priority_failures)
            + "\n",
        )


if __name__ == "__main__":
    main()
