#!/usr/bin/env python3
"""Track manually verified intervals. Media preparation never marks coverage."""
import argparse
import json
import re
import subprocess
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

CHANNELS = ("picture", "original_audio", "subtitles")
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".m4v", ".webm"}


def file_stamp(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def milliseconds(seconds):
    value = Decimal(seconds) * 1000
    if not value.is_finite():
        raise ValueError("Time must be finite.")
    return round(value)


def inventory(folder):
    result = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        match = re.search(r"(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Cannot identify the episode number: {path.name}")
        episode = f"EP{int(match.group()):02d}"
        if episode in result:
            raise ValueError(f"Multiple files for {episode}. Select one cut before starting.")
        command = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(path),
        ]
        duration = milliseconds(subprocess.check_output(command, text=True).strip())
        if duration < 1:
            raise ValueError(f"Invalid duration: {path.name}")
        result[episode] = {
            "file": str(path.resolve()), "stamp": file_stamp(path),
            "duration_ms": duration, "checked": {channel: [] for channel in CHANNELS},
        }
    if not result:
        raise ValueError("No episode videos in the chosen folder.")
    return result


def merge(ranges):
    result = []
    for start, end in sorted(ranges):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def gaps(ranges, duration):
    missing = []
    position = 0
    for start, end in merge(ranges):
        if position < start:
            missing.append([position, start])
        position = end
    if position < duration:
        missing.append([position, duration])
    return missing


def write_update(path, data):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("ledger", type=Path)
    init.add_argument("folder", type=Path)
    mark = commands.add_parser("mark")
    mark.add_argument("ledger", type=Path)
    mark.add_argument("episode")
    mark.add_argument("channel", choices=CHANNELS)
    mark.add_argument("start", help="Start in seconds")
    mark.add_argument("end", help="End in seconds, or END for the episode boundary")
    for name in ("status", "finish"):
        commands.add_parser(name).add_argument("ledger", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "init":
            if args.ledger.exists():
                raise ValueError("Ledger already exists. Use status to resume it.")
            data = inventory(args.folder)
            with args.ledger.open("x", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
            print(f"Created ledger for {len(data)} episodes. All intervals are unchecked.")
            return 0

        data = json.loads(args.ledger.read_text(encoding="utf-8"))
        if not data:
            raise ValueError("The ledger has no episodes.")
        for episode, entry in data.items():
            if file_stamp(Path(entry["file"])) != entry["stamp"]:
                raise ValueError(f"{episode} source changed. Start a ledger for the new cut.")

        if args.command == "mark":
            entry = data[args.episode.upper()]
            start = milliseconds(args.start)
            end = entry["duration_ms"] if args.end == "END" else milliseconds(args.end)
            if not 0 <= start < end <= entry["duration_ms"]:
                raise ValueError("The interval lies outside the episode.")
            checked = entry["checked"]
            checked[args.channel] = merge(checked[args.channel] + [[start, end]])
            write_update(args.ledger, data)
            return 0

        incomplete = {}
        for episode, entry in data.items():
            missing = {
                channel: gaps(entry["checked"][channel], entry["duration_ms"])
                for channel in CHANNELS
            }
            if any(missing.values()):
                incomplete[episode] = {channel: spans for channel, spans in missing.items() if spans}
        print(json.dumps({
            "time_unit": "ms",
            "episodes": len(data),
            "missing": incomplete,
        }, ensure_ascii=False, indent=2))
        return 1 if args.command == "finish" and incomplete else 0
    except (OSError, KeyError, ValueError, InvalidOperation, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
