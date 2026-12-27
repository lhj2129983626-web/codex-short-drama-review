#!/usr/bin/env python3
"""方案 B 本地免费代码漏斗：零云端 token 完成字幕 OCR、违规词检索、轻量音频转写与音字比对、
镜头切点原分辨率抽帧及四角 AI 水印初筛，仅将极少数关键帧与疑点片段留给云端复核。

仅依赖本机轻量工具：ffmpeg/ffprobe、macOS Vision OCR、whisper-cli (whisper.cpp)、PIL、numpy。
不加载任何本地视觉大模型，低内存运行，绝不卡机。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
VISION_OCR_BIN = SCRIPT_DIR / "vision_ocr"
VISION_OCR_SRC = SCRIPT_DIR / "vision_ocr.swift"
DEFAULT_WHISPER_MODEL = Path.home() / ".cache" / "whisper" / "ggml-small.bin"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}

# =============================================================================
# 对齐 references/language-rules.md 的本地 0-token 规则词表
# =============================================================================
WORD_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    # 直接色情/性用品/生殖器底线线索（需结合语境确认）
    ("SEX_CONDOM", "性用品/避孕套线索", re.compile(
        r"\b(?:condoms?|prophylactics?|cond[oó]n(?:es)?|preservativos?|camisinhas?)\b", re.IGNORECASE
    )),
    ("SEX_GENITALS", "直接性器官/生殖器色情线索", re.compile(
        r"\b(?:genitals?|genitalia|penis(?:es)?|vaginas?|vulvas?|clitoris|testicles?|scrotum|genitales|genitais|p[eê]nis|pene|cl[ií]toris|test[ií]culos|escroto)\b",
        re.IGNORECASE,
    )),
    # 仅保留极端高危粗口、严重性羞辱、性剥削与直接色情短语线索（轻度如 hell/damn/shit/crap/bastard/asshole 等按 U19 免审）
    ("SEVERE_SEX_PROFANITY_EN", "严重性粗口/性剥削/强性羞辱线索（仅情节严重才报）", re.compile(
        r"\b(?:cunts?|motherfuck\w*|fuck\w*|twats?|wankers?|sluts?|whores?|hoes?|hookers?|harlots?|skanks?|bimbos?|milfs?|puss(?:y|ies)|dicks?|cocks?|tits?|boobs?|balls|pricks?|crotch|rape[ds]?|raping|prostitution|enslavement|get\s+hard)\b",
        re.IGNORECASE,
    )),
    ("SEVERE_SEX_INSULT_ES_PT", "西/葡语严重性羞辱/身材羞辱/色情线索（仅情节严重才报）", re.compile(
        r"\b(?:foda\w*|puta\w*|puto\w*|joder|jodid\w*|cabr[oó]n\w*|zorra\w*|perra\w*|gord[oa]s?|cerd[oa]s?|ah[ií]\s+abajo|desnud\w*)\b",
        re.IGNORECASE,
    )),
    # 性用品/春药线索（犯罪词 crime* 已按 U19 移出）
    ("SEX_APHRODISIAC", "春药/催情药线索", re.compile(
        r"\b(?:aphrodisiac\w*|afrodis[ií]ac\w*)\b", re.IGNORECASE
    )),
    # 2026-12-16 药品/保健品描述线索
    ("DRUG_HEALTH_2026", "2026-12-16 药品/保健品描述线索", re.compile(
        r"\b(?:medicine\w*|medication\w*|meds|pills?|capsules?|tablets?|laxative\w*|ginseng|herbs?|herbal|wood\s+frog\s+oil|tonic\w*|supplements?|vitamins?|ointment\w*|remed(?:y|ies)|prescription\w*|antibiotic\w*|painkiller\w*|vaccine\w*|syrup\w*|pharmacy|morphine|sedative\w*|antidote|cold\s+med\w*)\b",
        re.IGNORECASE,
    )),
    # 2026-12-16 吸烟情节线索
    ("SMOKING_2026", "2026-12-16 吸烟线索（核实是否实际抽吸）", re.compile(
        r"\b(?:smok(?:e|es|ed|ing)|cigarette\w*|cigar\w*|tobacco|vape\w*)\b", re.IGNORECASE,
    )),
]

# 仅在画面非字幕区/四角检测的 AI 生成标志文字（避免与西语动词 veo 等正常台词混淆）
AI_WATERMARK_RE = re.compile(
    r"(?:\b(?:veo|sora|kling|runway|luma|pika|hailuo|minimax|seedance|jimeng|vidu|pixverse|capcut|jianying)\b|可灵|即梦|剪映|海螺|AI生成|AI\s*Generated)",
    re.IGNORECASE,
)

# 中文字符检测（外语短剧出现汉字需警惕混入）
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
# 连续重复单词检测（如 "semana semana"）
DUP_WORD_RE = re.compile(r"\b([A-Za-zÀ-ÿ]{3,})\s+\1\b", re.IGNORECASE)


def fmt_tc(seconds: float) -> str:
    seconds = max(0.0, seconds)
    ms = int(round(seconds * 1000))
    return f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


def fmt_mmss(seconds: float) -> str:
    s = max(0, int(math.floor(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_range_delivery(start_s: float, end_s: float, duration: float) -> str:
    """按用户 2026-11-21 交付格式：起点向下取整，终点 +1 秒后向上取整（不超过片尾）。"""
    s = max(0, int(math.floor(start_s)))
    e_raw = min(duration, end_s + 1.0)
    e = int(math.ceil(e_raw))
    if e <= s:
        e = min(int(math.ceil(duration)), s + 1)
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def ensure_vision_ocr() -> Path:
    if VISION_OCR_BIN.is_file() and os.access(VISION_OCR_BIN, os.X_OK):
        if not VISION_OCR_SRC.is_file() or VISION_OCR_BIN.stat().st_mtime >= VISION_OCR_SRC.stat().st_mtime:
            return VISION_OCR_BIN
    if not VISION_OCR_SRC.is_file():
        raise RuntimeError(f"Vision OCR 源码缺失: {VISION_OCR_SRC}")
    if not shutil.which("swiftc"):
        raise RuntimeError("未找到 swiftc，无法编译原生 Vision OCR 工具")
    run_cmd(["swiftc", "-O", str(VISION_OCR_SRC), "-o", str(VISION_OCR_BIN)])
    return VISION_OCR_BIN


def probe_video(video: Path) -> dict:
    out = run_cmd([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)
    ]).stdout
    info = json.loads(out)
    vstreams = [
        s for s in info.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    astreams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not vstreams:
        raise RuntimeError(f"无可用视频流: {video}")
    dur = float(info.get("format", {}).get("duration") or vstreams[0].get("duration") or 0)
    if dur <= 0:
        raise RuntimeError(f"无法读取视频时长: {video}")
    return {
        "duration": dur,
        "width": int(vstreams[0].get("width", 0)),
        "height": int(vstreams[0].get("height", 0)),
        "video_index": vstreams[0]["index"],
        "has_audio": len(astreams) > 0,
        "audio_index": astreams[0]["index"] if astreams else None,
    }


def detect_scene_cuts(video: Path, threshold: float, duration: float) -> list[float]:
    """用 ffmpeg scene 变化检测提取镜头切点时间列表（秒）。"""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-i", str(video),
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    pts_re = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
    cuts = [0.0]
    for line in proc.stderr.splitlines():
        if "pts_time:" in line:
            m = pts_re.search(line)
            if m:
                t = float(m.group(1))
                if 0.0 < t < duration:
                    cuts.append(t)
    cuts = sorted(set(round(c, 3) for c in cuts))
    # 合并过于接近的切点（<0.35s 视为同一次转场）
    merged: list[float] = []
    for c in cuts:
        if not merged or c - merged[-1] >= 0.35:
            merged.append(c)
    return merged


def select_keyframe_timestamps(cuts: list[float], duration: float, max_static_gap: float) -> list[dict]:
    """每个镜头区间取 1-2 个原分辨率关键帧；超过 max_static_gap 秒的静止镜头按间隔保底补帧。"""
    boundaries = list(cuts) + [duration]
    selected: list[dict] = []
    for i in range(len(boundaries) - 1):
        seg_start = boundaries[i]
        seg_end = boundaries[i + 1]
        seg_len = seg_end - seg_start
        if seg_len < 0.08:
            continue
        if seg_len <= 2.5:
            # 常规/短镜头取中点 1 帧（每个镜头均保留原分辨率帧）
            t = min(duration - 0.05, seg_start + seg_len * 0.5)
            selected.append({"time": round(max(0.0, t), 3), "reason": "scene_mid", "shot": i + 1})
        elif seg_len <= max_static_gap + 1.0:
            # 中长镜头取前段 + 后段（覆盖人物动作与道具出现）
            t1 = seg_start + min(0.45, seg_len * 0.25)
            t2 = seg_end - min(0.45, seg_len * 0.25)
            selected.append({"time": round(t1, 3), "reason": "scene_start", "shot": i + 1})
            if t2 - t1 >= 1.0:
                selected.append({"time": round(t2, 3), "reason": "scene_end", "shot": i + 1})
        else:
            # 长镜头：头 + 每 max_static_gap 秒补 1 帧 + 尾
            t = seg_start + 0.35
            while t < seg_end - 0.5:
                selected.append({"time": round(t, 3), "reason": "long_shot_sample", "shot": i + 1})
                t += max_static_gap
            tail = seg_end - 0.35
            if not selected or tail - selected[-1]["time"] >= 0.8:
                selected.append({"time": round(tail, 3), "reason": "scene_end", "shot": i + 1})

    # 确保片尾有覆盖
    if not selected or (duration - selected[-1]["time"]) > 1.5:
        selected.append({"time": round(max(0.0, duration - 0.25), 3), "reason": "tail_guard", "shot": len(boundaries) - 1})

    # 去重（间隔 <0.35s 合并）
    dedup: list[dict] = []
    for item in sorted(selected, key=lambda x: x["time"]):
        if not dedup or item["time"] - dedup[-1]["time"] >= 0.35:
            dedup.append(item)
    return dedup


def extract_uniform_frames(video: Path, out_dir: Path, interval: float) -> list[dict]:
    """用单次 ffmpeg fps 滤镜高速抽取 0.5s 临时扫描帧（原尺寸 JPG，极快、低内存）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / interval
    pattern = str(out_dir / "scan_%05d.jpg")
    run_cmd([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
        "-vf", f"fps={fps:.6f}", "-q:v", "3", pattern,
    ])
    files = sorted(out_dir.glob("scan_*.jpg"))
    frames = []
    for idx, f in enumerate(files):
        t = round(idx * interval, 3)
        frames.append({"file": str(f), "time": t, "tag": f"scan_{idx+1:05d}"})
    return frames


def extract_single_frame(video: Path, timestamp: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-ss", f"{max(0.0, timestamp):.4f}", "-i", str(video),
        "-frames:v", "1", "-q:v", "2", str(out_path),
    ])


def run_vision_ocr(ocr_bin: Path, manifest_items: list[dict], out_json: Path, langs: str) -> list[dict]:
    if not manifest_items:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(manifest_items, tf, ensure_ascii=False)
        manifest_path = Path(tf.name)
    try:
        run_cmd([str(ocr_bin), str(manifest_path), str(out_json), langs, "4"])
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        manifest_path.unlink(missing_ok=True)


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\sÀ-ÿ]", " ", s.lower())).strip()


def analyze_ocr_results(
    ocr_frames: list[dict],
    duration: float,
    expect_cjk: bool,
) -> dict:
    """分析全帧 OCR 结果：输出完整字幕流、规则命中项（带红框坐标）及异常质量线索。"""
    subtitle_timeline: list[dict] = []
    raw_hits: list[dict] = []

    for frame in ocr_frames:
        t = float(frame["time"])
        fpath = frame.get("path", "")
        sub_lines = []
        for line in frame.get("lines", []):
            text = line.get("text", "").strip()
            box = line.get("box", [0, 0, 1, 1])
            conf = float(line.get("confidence", 0))
            if not text:
                continue
            y_center = (box[1] + box[3]) * 0.5
            x_center = (box[0] + box[2]) * 0.5
            in_subtitle_zone = y_center >= 0.62
            in_corner = (x_center <= 0.25 or x_center >= 0.75) and (y_center <= 0.16 or y_center >= 0.88)
            zone = "subtitle" if in_subtitle_zone else ("corner" if in_corner else "scene_text")
            if in_subtitle_zone:
                sub_lines.append({"text": text, "box": box})

            # 1) 规则词表匹配
            for rule_id, rule_desc, pattern in WORD_RULES:
                for m in pattern.finditer(text):
                    matched = m.group(0)
                    raw_hits.append({
                        "rule": rule_id,
                        "desc": rule_desc,
                        "matched": matched,
                        "text": text,
                        "zone": zone,
                        "time": t,
                        "box": box,
                        "confidence": conf,
                        "frame_path": fpath,
                    })

            # 1.5) AI 水印文字仅在四角/非字幕区检测，避免西语 veo 等台词误报
            if zone != "subtitle":
                for m in AI_WATERMARK_RE.finditer(text):
                    raw_hits.append({
                        "rule": "AI_WATERMARK_TEXT",
                        "desc": "疑似 AI 生成角标文字",
                        "matched": m.group(0),
                        "text": text,
                        "zone": zone,
                        "time": t,
                        "box": box,
                        "confidence": conf,
                        "frame_path": fpath,
                    })

            # 2) 外语剧混入中文字符
            if not expect_cjk and CJK_RE.search(text):
                raw_hits.append({
                    "rule": "UNEXPECTED_CJK",
                    "desc": "外语剧画面/字幕混入中文字符",
                    "matched": "".join(CJK_RE.findall(text)),
                    "text": text,
                    "zone": zone,
                    "time": t,
                    "box": box,
                    "confidence": conf,
                    "frame_path": fpath,
                })

            # 4) U17 西/葡语键盘 space 键检测
            if text.strip().lower() == "space" and y_center >= 0.55 and 0.2 <= x_center <= 0.8:
                raw_hits.append({
                    "rule": "U17_KEYBOARD_SPACE",
                    "desc": "U17 疑似屏幕键盘显示英文 space",
                    "matched": text,
                    "text": text,
                    "zone": zone,
                    "time": t,
                    "box": box,
                    "confidence": conf,
                    "frame_path": fpath,
                })

            # 5) 连续重复单词（字幕质检）
            if in_subtitle_zone:
                dm = DUP_WORD_RE.search(text)
                if dm:
                    raw_hits.append({
                        "rule": "SUB_DUP_WORD",
                        "desc": "疑似字幕单词异常重复",
                        "matched": dm.group(0),
                        "text": text,
                        "zone": zone,
                        "time": t,
                        "box": box,
                        "confidence": conf,
                        "frame_path": fpath,
                    })

        if sub_lines:
            joined = " ".join(s["text"] for s in sorted(sub_lines, key=lambda x: x["box"][1]))
            subtitle_timeline.append({"time": t, "text": joined, "lines": sub_lines})

    # 聚合连续相同字幕段
    sub_segments: list[dict] = []
    for item in subtitle_timeline:
        norm = normalize_text(item["text"])
        if not norm:
            continue
        if (
            sub_segments
            and item["time"] - sub_segments[-1]["end"] <= 1.1
            and (
                norm == sub_segments[-1]["_norm"]
                or norm in sub_segments[-1]["_norm"]
                or sub_segments[-1]["_norm"] in norm
            )
        ):
            sub_segments[-1]["end"] = item["time"]
            if len(item["text"]) > len(sub_segments[-1]["text"]):
                sub_segments[-1]["text"] = item["text"]
                sub_segments[-1]["_norm"] = norm
        else:
            sub_segments.append({
                "start": item["time"],
                "end": item["time"],
                "text": item["text"],
                "_norm": norm,
            })
    for seg in sub_segments:
        seg.pop("_norm", None)

    # 聚合连续命中（同规则+同词，间隔 <= 1.6s 合并为同一事件区间）
    grouped: list[dict] = []
    for h in sorted(raw_hits, key=lambda x: (x["rule"], x["matched"].lower(), x["time"])):
        if (
            grouped
            and grouped[-1]["rule"] == h["rule"]
            and grouped[-1]["matched"].lower() == h["matched"].lower()
            and h["time"] - grouped[-1]["end"] <= 1.6
        ):
            grouped[-1]["end"] = h["time"]
            grouped[-1]["frame_count"] += 1
            if h["confidence"] > grouped[-1]["confidence"]:
                grouped[-1]["best_time"] = h["time"]
                grouped[-1]["box"] = h["box"]
                grouped[-1]["text"] = h["text"]
                grouped[-1]["confidence"] = h["confidence"]
                grouped[-1]["frame_path"] = h["frame_path"]
        else:
            grouped.append({
                "rule": h["rule"],
                "desc": h["desc"],
                "matched": h["matched"],
                "text": h["text"],
                "zone": h["zone"],
                "start": h["time"],
                "end": h["time"],
                "best_time": h["time"],
                "box": h["box"],
                "confidence": h["confidence"],
                "frame_count": 1,
                "frame_path": h["frame_path"],
            })

    grouped.sort(key=lambda x: x["start"])
    for g in grouped:
        g["delivery_range"] = fmt_range_delivery(g["start"], g["end"], duration)

    return {
        "subtitle_segments": sub_segments,
        "text_hits": grouped,
    }


def detect_intra_shot_anomalies(
    scan_frames: list[dict],
    existing_times: list[float],
    max_extra: int = 20,
) -> list[dict]:
    """0-token 防漏补抽：在 0.5s 全帧扫描序列上抓出两张关键帧之间的同镜头突发画面。
    1) 4x4 局部块突变：全图没切镜但局部突然有剧烈动作（掀衣、弯腰、突然举起带标道具等）；
    2) 肤色占比突增：突然露出大片皮肤/走光；
    3) 鲜红占比突增：突然出现鲜血/伤口特写。
    """
    if len(scan_frames) < 2 or max_extra <= 0:
        return []

    candidates: list[dict] = []
    prev_gray: np.ndarray | None = None
    prev_skin = 0.0
    prev_red = 0.0

    for sf in scan_frames:
        t = float(sf["time"])
        with Image.open(sf["file"]) as im:
            small = im.convert("RGB").resize((240, 384))
            rgb = np.asarray(small, dtype=np.float32)

        # 灰度用于 4x4 局部块帧差（避开底部字幕条 y>=0.85）
        body_rgb = rgb[32:328, :, :]  # 约 y ∈ [0.08, 0.85]
        gray = 0.299 * body_rgb[:, :, 0] + 0.587 * body_rgb[:, :, 1] + 0.114 * body_rgb[:, :, 2]

        r, g, b = body_rgb[:, :, 0], body_rgb[:, :, 1], body_rgb[:, :, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        skin_mask = (
            (r > 95) & (g > 40) & (b > 20)
            & ((cmax - cmin) > 15)
            & (np.abs(r - g) > 15)
            & (r > g) & (r > b)
        )
        skin_ratio = float(np.mean(skin_mask))

        red_mask = (r > 130) & (r > 1.75 * g) & (r > 1.85 * b) & (g < 85) & (b < 85)
        red_ratio = float(np.mean(red_mask))

        if prev_gray is not None:
            diff = np.abs(gray - prev_gray)
            global_diff = float(np.mean(diff))
            # 仅关注“未触发切镜”的同镜头内部（global_diff < 28）
            if global_diff < 28.0:
                bh, bw = diff.shape[0] // 4, diff.shape[1] // 4
                block_means = [
                    float(np.mean(diff[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]))
                    for i in range(4) for j in range(4)
                ]
                max_block = max(block_means)
                ratio = max_block / (global_diff + 1.0)
                skin_delta = skin_ratio - prev_skin
                red_delta = red_ratio - prev_red

                reasons = []
                score = 0.0
                if max_block >= 30.0 and ratio >= 2.1:
                    reasons.append("local_motion_spike")
                    score = max(score, max_block * 1.2)
                if skin_delta >= 0.045:
                    reasons.append("skin_spike")
                    score = max(score, skin_delta * 600.0)
                if red_delta >= 0.012:
                    reasons.append("blood_red_spike")
                    score = max(score, red_delta * 1800.0)

                if reasons:
                    # 离已有关键帧太近（<0.45s）则说明已覆盖，不重复补抽
                    if not any(abs(t - et) < 0.45 for et in existing_times):
                        candidates.append({
                            "time": round(t, 3),
                            "reason": "+".join(reasons),
                            "score": round(score, 2),
                            "shot": 0,
                        })

        prev_gray = gray
        prev_skin = skin_ratio
        prev_red = red_ratio

    # 同类连续帧去重（按分数降序贪心选取，确保补抽帧之间间隔 >= 0.9s）
    candidates.sort(key=lambda x: x["score"], reverse=True)
    picked: list[dict] = []
    for c in candidates:
        if len(picked) >= max_extra:
            break
        if any(abs(c["time"] - p["time"]) < 0.9 for p in picked):
            continue
        picked.append(c)
    picked.sort(key=lambda x: x["time"])
    return picked


def detect_corner_watermarks(
    scan_frames: list[dict],
    ocr_bin: Path,
    langs: str,
    out_dir: Path,
) -> dict:
    """0-token 本地四角 AI 标志初筛：
    1) 跨帧静止像素稳定性 + 高边缘对比度检测（揪出持续静态/半透明角标）；
    2) 0.5s 全帧四角边缘突变检测（揪出 <2s 短闪角标/水印）；
    3) 对抽样四角及全部四角突变帧做 1:1 原像素 Vision OCR。
    """
    if not scan_frames:
        return {"static_suspects": [], "corner_ocr_hits": [], "flash_frames_checked": 0, "checked_frames": 0}

    # 定义四角相对区域 (name, x1, y1, x2, y2)
    corners_spec = [
        ("top_left", 0.0, 0.0, 0.24, 0.13),
        ("top_right", 0.76, 0.0, 1.0, 0.13),
        ("bottom_left", 0.0, 0.87, 0.24, 1.0),
        ("bottom_right", 0.76, 0.87, 1.0, 1.0),
    ]

    # 1) 全量 0.5s 帧快速扫四角缩略灰度：同时服务静态水印统计 + 短闪边缘突变捕获
    stat_step = max(1, len(scan_frames) // 80)
    stacks: dict[str, list[np.ndarray]] = {name: [] for name, *_ in corners_spec}
    prev_corner_edge: dict[str, float] = {}
    flash_indices: set[int] = set()

    for idx, sf in enumerate(scan_frames):
        with Image.open(sf["file"]) as im:
            w, h = im.size
            gray = im.convert("L")
            for name, rx1, ry1, rx2, ry2 in corners_spec:
                crop = gray.crop((int(w * rx1), int(h * ry1), int(w * rx2), int(h * ry2)))
                arr = np.asarray(crop.resize((120, 72)), dtype=np.float32)
                if idx % stat_step == 0:
                    stacks[name].append(arr)
                # 计算四角高对比边缘密度，若相邻 0.5s 突然激增则标为疑似短闪角标帧
                gx = np.abs(np.diff(arr, axis=1))
                gy = np.abs(np.diff(arr, axis=0))
                edge_density = float(np.mean(gx > 25.0) + np.mean(gy > 25.0)) * 0.5
                if name in prev_corner_edge and (edge_density - prev_corner_edge[name]) >= 0.045:
                    flash_indices.add(idx)
                prev_corner_edge[name] = edge_density

    suspects: list[dict] = []
    corner_dir = out_dir / "corner_checks"
    corner_dir.mkdir(parents=True, exist_ok=True)

    # 静态高对比水印统计
    mid_frame = scan_frames[len(scan_frames) // 2]
    with Image.open(mid_frame["file"]) as mid_im:
        mw, mh = mid_im.size
        for name, rx1, ry1, rx2, ry2 in corners_spec:
            arr = np.stack(stacks[name], axis=0)  # (N, H, W)
            if arr.shape[0] < 5:
                continue
            med = np.median(arr, axis=0)
            std = np.std(arr, axis=0)
            gx = np.abs(np.diff(med, axis=1))
            gy = np.abs(np.diff(med, axis=0))
            grad = np.zeros_like(med)
            grad[:, :-1] += gx
            grad[:-1, :] += gy
            static_edge_mask = (std < 14.0) & (grad > 22.0)
            static_edge_ratio = float(np.mean(static_edge_mask))
            crop_orig = mid_im.crop((int(mw * rx1), int(mh * ry1), int(mw * rx2), int(mh * ry2)))
            crop_path = corner_dir / f"sample_{name}_{mid_frame['time']:07.2f}s.jpg"
            crop_orig.save(crop_path, quality=95)
            if static_edge_ratio >= 0.008:
                suspects.append({
                    "corner": name,
                    "reason": "static_high_contrast_pattern",
                    "static_edge_ratio": round(static_edge_ratio, 4),
                    "sample_image": str(crop_path),
                    "note": "检测到跨帧持续静止的高对比度边缘，疑似固定角标/台标/AI水印，请复核原图",
                })

    # 2) 每 2 秒抽样帧 + 全部四角短闪突变帧，合并跑 1:1 原像素四角 Vision OCR
    ocr_step = max(1, int(round(2.0 / 0.5)))
    ocr_indices = sorted(set(range(0, len(scan_frames), ocr_step)) | flash_indices)
    corner_ocr_manifest: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="corner_ocr_") as tmp:
        tmp_path = Path(tmp)
        for idx, frame_idx in enumerate(ocr_indices):
            sf = scan_frames[frame_idx]
            with Image.open(sf["file"]) as im:
                w, h = im.size
                cw, ch = int(w * 0.24), int(h * 0.13)
                canvas = Image.new("RGB", (cw * 2, ch * 2), (0, 0, 0))
                boxes = [
                    (0, 0, (0, 0, cw, ch)),
                    (cw, 0, (w - cw, 0, w, ch)),
                    (0, ch, (0, h - ch, cw, h)),
                    (cw, ch, (w - cw, h - ch, w, h)),
                ]
                for px, py, box in boxes:
                    canvas.paste(im.crop(box), (px, py))
                p = tmp_path / f"corners_{idx:04d}_{sf['time']:07.2f}s.jpg"
                canvas.save(p, quality=92)
                corner_ocr_manifest.append({"file": str(p), "time": sf["time"], "tag": sf["file"]})

        corner_ocr_json = tmp_path / "corner_ocr.json"
        corner_ocr_res = run_vision_ocr(ocr_bin, corner_ocr_manifest, corner_ocr_json, langs)
        corner_ocr_hits: list[dict] = []
        for entry in corner_ocr_res:
            for line in entry.get("lines", []):
                txt = line.get("text", "").strip()
                if len(txt) < 2:
                    continue
                box = line.get("box", [0, 0, 1, 1])
                cx = (box[0] + box[2]) * 0.5
                cy = (box[1] + box[3]) * 0.5
                cname = (
                    "top_left" if cx < 0.5 and cy < 0.5 else
                    "top_right" if cx >= 0.5 and cy < 0.5 else
                    "bottom_left" if cx < 0.5 and cy >= 0.5 else
                    "bottom_right"
                )
                src_frame = entry.get("tag", "")
                saved_crop = ""
                if src_frame and Path(src_frame).is_file():
                    with Image.open(src_frame) as orig:
                        ow, oh = orig.size
                        for n, rx1, ry1, rx2, ry2 in corners_spec:
                            if n == cname:
                                cp = corner_dir / f"hit_{cname}_{entry['time']:07.2f}s.jpg"
                                orig.crop((int(ow * rx1), int(oh * ry1), int(ow * rx2), int(oh * ry2))).save(cp, quality=95)
                                saved_crop = str(cp)
                                break
                corner_ocr_hits.append({
                    "time": entry["time"],
                    "corner": cname,
                    "text": txt,
                    "confidence": line.get("confidence", 0),
                    "image": saved_crop,
                })

    grid_path = corner_dir / "corners_sample_grid.jpg"
    sample_imgs = sorted(corner_dir.glob("sample_*.jpg"))
    if len(sample_imgs) == 4:
        ims = [Image.open(p) for p in sample_imgs]
        cw = max(i.width for i in ims)
        ch = max(i.height for i in ims)
        grid = Image.new("RGB", (cw * 2 + 12, ch * 2 + 44), (24, 24, 24))
        draw = ImageDraw.Draw(grid)
        positions = [(4, 18), (cw + 8, 18), (4, ch + 36), (cw + 8, ch + 36)]
        labels = [p.stem for p in sample_imgs]
        for im, (px, py), lbl in zip(ims, positions, labels):
            grid.paste(im, (px, py))
            draw.text((px, py - 14), lbl, fill=(255, 220, 80))
            im.close()
        grid.save(grid_path, quality=92)

    return {
        "checked_frames": len(scan_frames),
        "flash_frames_checked": len(flash_indices),
        "static_suspects": suspects,
        "corner_ocr_hits": corner_ocr_hits,
        "sample_grid": str(grid_path) if grid_path.is_file() else "",
    }


def detect_beep_segments(wav_path: Path) -> list[dict]:
    """纯 numpy 频谱分析检测疑似消音哔音（约 700Hz–1600Hz 窄带纯音）。"""
    beeps: list[dict] = []
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if not raw or sr <= 0:
        return []
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    win = int(sr * 0.1)  # 100ms 窗口
    hop = int(sr * 0.05)  # 50ms 步进
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    band = (freqs >= 750) & (freqs <= 1500)

    active_start = None
    active_peak = 0.0
    for pos in range(0, len(samples) - win, hop):
        seg = samples[pos:pos + win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.03:
            if active_start is not None:
                end_t = pos / sr
                if end_t - active_start >= 0.12:
                    beeps.append({"start": round(active_start, 2), "end": round(end_t, 2), "peak_hz": round(active_peak, 1)})
                active_start = None
            continue
        spec = np.abs(np.fft.rfft(seg * np.hanning(win)))
        total_energy = float(np.sum(spec * spec)) + 1e-9
        band_spec = spec[band]
        peak_idx = int(np.argmax(band_spec))
        peak_energy = float(band_spec[peak_idx] ** 2)
        # 局部 3 个频点集中了总能量的 55% 以上，说明是纯音哔声
        lo = max(0, peak_idx - 2)
        hi = min(len(band_spec), peak_idx + 3)
        tonal_ratio = float(np.sum(band_spec[lo:hi] ** 2)) / total_energy
        t = pos / sr
        if tonal_ratio >= 0.55:
            if active_start is None:
                active_start = t
                active_peak = float(freqs[band][peak_idx])
        else:
            if active_start is not None:
                if t - active_start >= 0.12:
                    beeps.append({"start": round(active_start, 2), "end": round(t, 2), "peak_hz": round(active_peak, 1)})
                active_start = None
    if active_start is not None:
        end_t = len(samples) / sr
        if end_t - active_start >= 0.12:
            beeps.append({"start": round(active_start, 2), "end": round(end_t, 2), "peak_hz": round(active_peak, 1)})
    return beeps


def run_audio_funnel(
    video: Path,
    out_dir: Path,
    duration: float,
    whisper_model: Path,
    whisper_lang: str,
    subtitle_segments: list[dict],
) -> dict:
    """0-token 本地轻量音频转写 + 违禁词扫描 + 音字双向 Diff + 异常音频 3-5 秒切片提取。"""
    wav_path = out_dir / "audio_16k.wav"
    run_cmd([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ])

    beeps = detect_beep_segments(wav_path)
    result: dict = {
        "whisper_available": False,
        "whisper_model": str(whisper_model),
        "transcript": [],
        "audio_word_hits": [],
        "beep_segments": beeps,
        "audio_without_sub": [],
        "sub_without_audio": [],
        "suspect_clips": [],
    }

    whisper_bin = shutil.which("whisper-cli")
    if not whisper_bin or not whisper_model.is_file():
        result["warning"] = (
            f"未找到 whisper-cli 或语音模型 ({whisper_model})，已跳过本地 ASR 转写，"
            "仅完成哔音波形检测。"
        )
        return result

    result["whisper_available"] = True
    json_prefix = out_dir / "whisper_out"
    cmd = [
        whisper_bin, "-m", str(whisper_model), "-f", str(wav_path),
        "-oj", "-of", str(json_prefix), "-t", "4",
    ]
    if whisper_lang and whisper_lang != "auto":
        cmd.extend(["-l", whisper_lang])
    else:
        cmd.extend(["-l", "auto"])
    run_cmd(cmd)

    wjson_path = Path(f"{json_prefix}.json")
    wdata = json.loads(wjson_path.read_text(encoding="utf-8"))
    segments: list[dict] = []
    for item in wdata.get("transcription", []):
        off = item.get("offsets", {})
        s = float(off.get("from", 0)) / 1000.0
        e = float(off.get("to", 0)) / 1000.0
        txt = item.get("text", "").strip()
        # 过滤 whisper 常见的非语音占位标记
        if not txt or re.fullmatch(r"[\[\(（].*[\]\)）]", txt):
            continue
        segments.append({"start": round(s, 2), "end": round(e, 2), "text": txt})
    result["transcript"] = segments

    # 1) 用 ASR 词表命中定位原词和语境，供人工核对文字及独立内容项
    audio_hits: list[dict] = []
    for seg in segments:
        for rule_id, rule_desc, pattern in WORD_RULES:
            for m in pattern.finditer(seg["text"]):
                audio_hits.append({
                    "rule": rule_id,
                    "desc": rule_desc,
                    "matched": m.group(0),
                    "text": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "delivery_range": fmt_range_delivery(seg["start"], seg["end"], duration),
                })
    result["audio_word_hits"] = audio_hits

    # 2) 音字双向 Diff（抓有音无字、有字无音）
    for seg in segments:
        words = normalize_text(seg["text"]).split()
        if len(words) < 3:
            continue
        has_overlap = any(
            not (sub["end"] < seg["start"] - 1.5 or sub["start"] > seg["end"] + 1.5)
            for sub in subtitle_segments
        )
        if not has_overlap:
            result["audio_without_sub"].append({
                "start": seg["start"],
                "end": seg["end"],
                "delivery_range": fmt_range_delivery(seg["start"], seg["end"], duration),
                "audio_text": seg["text"],
            })

    for sub in subtitle_segments:
        words = normalize_text(sub["text"]).split()
        if len(words) < 3:
            continue
        has_overlap = any(
            not (seg["end"] < sub["start"] - 1.8 or seg["start"] > sub["end"] + 1.8)
            for seg in segments
        )
        if not has_overlap:
            result["sub_without_audio"].append({
                "start": sub["start"],
                "end": sub["end"],
                "delivery_range": fmt_range_delivery(sub["start"], sub["end"], duration),
                "subtitle_text": sub["text"],
            })

    # 3) 仅将待复听窗口（词义/哔声/有音无字/有字无音）合并后切出 3–6 秒音频供复听
    windows: list[tuple[float, float, str]] = []
    for h in audio_hits:
        windows.append((max(0.0, h["start"] - 1.2), min(duration, h["end"] + 1.2), f"word:{h['matched']}"))
    for b in beeps:
        windows.append((max(0.0, b["start"] - 1.5), min(duration, b["end"] + 1.5), "beep_check"))
    for a in result["audio_without_sub"]:
        windows.append((max(0.0, a["start"] - 0.8), min(duration, a["end"] + 0.8), "audio_no_sub"))
    for s in result["sub_without_audio"]:
        windows.append((max(0.0, s["start"] - 0.8), min(duration, s["end"] + 0.8), "sub_no_audio"))

    windows.sort(key=lambda x: x[0])
    merged_win: list[list] = []
    for ws, we, reason in windows:
        if merged_win and ws <= merged_win[-1][1] + 0.8 and (we - merged_win[-1][0]) <= 8.0:
            merged_win[-1][1] = max(merged_win[-1][1], we)
            if reason not in merged_win[-1][2]:
                merged_win[-1][2].append(reason)
        else:
            merged_win.append([ws, we, [reason]])

    clips_dir = out_dir / "audio_suspects"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for idx, (ws, we, reasons) in enumerate(merged_win, 1):
        clip_path = clips_dir / f"suspect_{idx:03d}_{ws:06.2f}s_{we:06.2f}s.wav"
        run_cmd([
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-ss", f"{ws:.3f}", "-t", f"{max(0.5, we - ws):.3f}",
            "-i", str(wav_path), "-c", "copy", str(clip_path),
        ])
        result["suspect_clips"].append({
            "file": str(clip_path),
            "start": round(ws, 2),
            "end": round(we, 2),
            "delivery_range": fmt_range_delivery(ws, we, duration),
            "reasons": reasons,
        })

    # 清理整集大 WAV 以节省磁盘（异常切片已保存）
    wav_path.unlink(missing_ok=True)
    return result


def draw_red_box(image_path: Path, box: list[float], out_path: Path, label: str = "") -> None:
    """在原图上按归一化 [x1,y1,x2,y2] 或像素坐标精准绘制红框。"""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        x1, y1, x2, y2 = box
        if max(box) <= 1.05:
            x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
        pad = 6
        x1 = max(0, int(x1) - pad)
        y1 = max(0, int(y1) - pad)
        x2 = min(w - 1, int(x2) + pad)
        y2 = min(h - 1, int(y2) + pad)
        draw = ImageDraw.Draw(rgb)
        thickness = max(4, min(w, h) // 220)
        for t in range(thickness):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=(255, 30, 30))
        if label:
            draw.rectangle([x1, max(0, y1 - 24), min(w - 1, x1 + len(label) * 9 + 12), y1], fill=(255, 30, 30))
            draw.text((x1 + 4, max(0, y1 - 20)), label, fill=(255, 255, 255))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path, quality=93)


def process_episode(video: Path, ep_out: Path, args: argparse.Namespace, ocr_bin: Path) -> dict:
    t0 = time.time()
    ep_out.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    duration = info["duration"]

    # 1) 镜头切点检测 & 筛选关键帧时间点
    cuts = detect_scene_cuts(video, args.scene_threshold, duration)
    kf_specs = select_keyframe_timestamps(cuts, duration, args.max_static_gap)

    # 2) 抽取 0.5s 临时扫描帧供本地 OCR + 同镜头动作防漏检测 + 四角检测
    temp_scan_dir = ep_out / "_tmp_scan_frames"
    scan_frames = extract_uniform_frames(video, temp_scan_dir, args.ocr_interval)

    # 2.5) 同镜头内突发局部动作/肤色突增/鲜红血迹防漏补抽（0 token）
    extra_specs = detect_intra_shot_anomalies(
        scan_frames,
        [s["time"] for s in kf_specs],
        max_extra=args.max_extra_frames,
    )
    all_kf_specs = sorted(kf_specs + extra_specs, key=lambda x: x["time"])

    # 3) 导出镜头切点 + 防漏补抽原分辨率关键帧（不缩糊，供云端高效审品牌/激凸/衣着/伤情）
    kf_dir = ep_out / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    keyframes: list[dict] = []
    for idx, spec in enumerate(all_kf_specs, 1):
        kf_path = kf_dir / f"kf_{idx:04d}_{spec['time']:08.3f}s.jpg"
        extract_single_frame(video, spec["time"], kf_path)
        keyframes.append({
            "index": idx,
            "time": spec["time"],
            "timecode": fmt_tc(spec["time"]),
            "shot": spec.get("shot", 0),
            "reason": spec["reason"],
            "is_anomaly_extra": spec.get("shot", 0) == 0,
            "file": str(kf_path),
        })

    # 4) 全帧原生 Vision OCR（0 token）+ 违规词与字幕分析
    ocr_json = ep_out / "ocr_raw.json"
    ocr_frames = run_vision_ocr(ocr_bin, scan_frames, ocr_json, args.langs)
    expect_cjk = args.whisper_lang in ("zh", "zh-cn", "zh-tw")
    ocr_analysis = analyze_ocr_results(ocr_frames, duration, expect_cjk=expect_cjk)

    # 为 OCR 命中的每条问题直接保存原帧 + 自动画好红框图（0 token 自动出图！）
    ev_dir = ep_out / "ocr_evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    for idx, hit in enumerate(ocr_analysis["text_hits"], 1):
        src_p = Path(hit.get("frame_path", ""))
        if src_p.is_file():
            raw_copy = ev_dir / f"hit_{idx:03d}_{hit['rule']}_{hit['best_time']:07.2f}s_raw.jpg"
            boxed = ev_dir / f"hit_{idx:03d}_{hit['rule']}_{hit['best_time']:07.2f}s_boxed.jpg"
            shutil.copy2(src_p, raw_copy)
            draw_red_box(raw_copy, hit["box"], boxed, label=hit["matched"][:24])
            hit["raw_frame"] = str(raw_copy)
            hit["boxed_frame"] = str(boxed)
        hit.pop("frame_path", None)

    # 5) 四角 AI 水印本地初筛（0 token）
    corners = detect_corner_watermarks(scan_frames, ocr_bin, args.langs, ep_out)

    # 6) 轻量音频转写 + 音字双向 Diff（0 token）
    if info["has_audio"] and not args.skip_audio:
        audio_res = run_audio_funnel(
            video, ep_out, duration, Path(args.whisper_model).expanduser(),
            args.whisper_lang, ocr_analysis["subtitle_segments"],
        )
    else:
        audio_res = {"skipped": True, "has_audio": info["has_audio"]}

    # 清理非关键帧临时扫描图
    if not args.keep_temp:
        shutil.rmtree(temp_scan_dir, ignore_errors=True)

    elapsed = round(time.time() - t0, 2)
    naive_frames = len(scan_frames)
    reduction_pct = round((1.0 - len(keyframes) / max(1, naive_frames)) * 100.0, 1)

    report = {
        "episode": video.stem,
        "video": str(video.resolve()),
        "duration_seconds": round(duration, 3),
        "resolution": f"{info['width']}x{info['height']}",
        "elapsed_seconds": elapsed,
        "frame_stats": {
            "uniform_0_5s_frames": naive_frames,
            "scene_cuts_detected": len(cuts),
            "scene_keyframes": len(kf_specs),
            "anomaly_extra_frames": len(extra_specs),
            "keyframes_selected": len(keyframes),
            "reduction_percent": reduction_pct,
        },
        "keyframes": keyframes,
        "ocr": {
            "subtitle_segment_count": len(ocr_analysis["subtitle_segments"]),
            "text_hits": ocr_analysis["text_hits"],
            "subtitle_segments": ocr_analysis["subtitle_segments"],
        },
        "corners": corners,
        "audio": audio_res,
    }

    (ep_out / "funnel_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_episode_summary(ep_out / "funnel_summary.md", report)
    return report


def write_episode_summary(path: Path, r: dict) -> None:
    fs = r["frame_stats"]
    lines = [
        f"# {r['episode']} 本地免费漏斗预审报告",
        "",
        f"- **片源**：`{r['video']}`（{r['resolution']}，时长 {fmt_tc(r['duration_seconds'])}）",
        f"- **本机耗时**：{r['elapsed_seconds']}s（0 云端 token）",
        f"- **视觉抽帧压缩**：原 0.5s 全帧 `{fs['uniform_0_5s_frames']}` 张 → 原尺寸关键帧 **`{fs['keyframes_selected']}` 张**（镜头切点 {fs.get('scene_keyframes', fs['keyframes_selected'])} 张 + 同镜头防漏补抽 **{fs.get('anomaly_extra_frames', 0)}** 张，总减少 **{fs['reduction_percent']}%**）",
        "",
        "## 一、OCR 本地命中（字幕/道具文字/内容红线候选）",
    ]
    hits = r["ocr"]["text_hits"]
    if not hits:
        lines.append("- 未命中本地词表规则。")
    else:
        for h in hits:
            boxed = h.get("boxed_frame", "")
            link = f" [原帧 {fmt_tc(h['best_time'])[:-2]}](file://{boxed})" if boxed else ""
            lines.append(
                f"- {h['delivery_range']}｜{h['desc']}（`{h['matched']}`，{h['zone']}）。原文 `{h['text']}`。{link}"
            )

    lines.extend(["", "## 二、音频本地转写与音字双向 Diff"])
    aud = r["audio"]
    if aud.get("skipped"):
        lines.append("- 已跳过或无音轨。")
    else:
        if aud.get("warning"):
            lines.append(f"- ⚠️ {aud['warning']}")
        lines.append(f"- ASR 转写句数：{len(aud.get('transcript', []))}；检测到疑似哔音段：{len(aud.get('beep_segments', []))}；需复听异常音频切片：**{len(aud.get('suspect_clips', []))}** 个")
        if aud.get("audio_word_hits"):
            lines.append("- 原声词表命中用于定位词义和字幕。脏话原声无需消音。")
        for h in aud.get("audio_word_hits", []):
            lines.append(f"- 🔊 原声词义定位 `{h['delivery_range']}` **[{h['rule']}]** `{h['matched']}` — `{h['text']}`")
        for b in aud.get("beep_segments", []):
            lines.append(f"- 🔊 疑似哔声 `{fmt_tc(b['start'])}-{fmt_tc(b['end'])}`（峰值 {b['peak_hz']}Hz）")
        for a in aud.get("audio_without_sub", []):
            lines.append(f"- ⚠️ 有音无字 `{a['delivery_range']}` — 音频：`{a['audio_text']}`")
        for s in aud.get("sub_without_audio", []):
            lines.append(f"- ⚠️ 有字无音 `{s['delivery_range']}` — 字幕：`{s['subtitle_text']}`")
        for c in aud.get("suspect_clips", []):
            lines.append(f"- 🎧 待复听切片 `{c['delivery_range']}` ({', '.join(c['reasons'])})：`{c['file']}`")

    lines.extend(["", "## 三、四角 AI 生成标志本地初筛"])
    cor = r["corners"]
    lines.append(f"- 抽检帧数：{cor.get('checked_frames', 0)}；静态高对比疑点：{len(cor.get('static_suspects', []))}；四角文字命中：{len(cor.get('corner_ocr_hits', []))}")
    if cor.get("sample_grid"):
        lines.append(f"- 四角抽样核验拼图：`{cor['sample_grid']}`")
    for sp in cor.get("static_suspects", []):
        lines.append(f"- ⚠️ `{sp['corner']}` 静态边缘比 {sp['static_edge_ratio']} — `{sp['sample_image']}`")
    for ch in cor.get("corner_ocr_hits", []):
        lines.append(f"- ⚠️ `{fmt_tc(ch['time'])}` `{ch['corner']}` 检出文字 `{ch['text']}` — `{ch['image']}`")

    lines.extend(["", "## 四、云端极简复核清单（仅看以下去重原图）"])
    lines.append(f"- 关键帧目录：`{Path(r['keyframes'][0]['file']).parent if r['keyframes'] else ''}`（共 {len(r['keyframes'])} 张原分辨率帧）")
    extra_kfs = [k for k in r["keyframes"] if k.get("is_anomaly_extra")]
    if extra_kfs:
        lines.append(f"- **重点关注（同镜头动作/肤色/鲜红防漏补抽，共 {len(extra_kfs)} 张）**：")
        for ek in extra_kfs:
            lines.append(f"  - `{ek['timecode']}` [{ek['reason']}]：`{ek['file']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> None:
    src = Path(args.input).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    if src.is_file():
        videos = [src]
    elif src.is_dir():
        videos = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    else:
        raise SystemExit(f"输入路径不存在: {src}")
    if not videos:
        raise SystemExit(f"未找到可用视频文件: {src}")

    ocr_bin = ensure_vision_ocr()
    out_root.mkdir(parents=True, exist_ok=True)
    all_reports = []
    for v in videos:
        ep_out = out_root / v.stem if len(videos) > 1 else out_root
        print(f"[local_funnel] 处理 {v.name} ...", flush=True)
        rep = process_episode(v, ep_out, args, ocr_bin)
        fs = rep["frame_stats"]
        print(
            f"[local_funnel] 完成 {v.name}: {rep['elapsed_seconds']}s | "
            f"帧数 {fs['uniform_0_5s_frames']} -> {fs['keyframes_selected']} (-{fs['reduction_percent']}%) | "
            f"OCR命中 {len(rep['ocr']['text_hits'])} | "
            f"异常音频切片 {len(rep['audio'].get('suspect_clips', []))} | "
            f"四角疑点 {len(rep['corners'].get('static_suspects', [])) + len(rep['corners'].get('corner_ocr_hits', []))}",
            flush=True,
        )
        all_reports.append(rep)

    # 汇总总览
    total_naive = sum(r["frame_stats"]["uniform_0_5s_frames"] for r in all_reports)
    total_kf = sum(r["frame_stats"]["keyframes_selected"] for r in all_reports)
    total_red = round((1.0 - total_kf / max(1, total_naive)) * 100.0, 1)
    summary_lines = [
        "# 全剧本地漏斗预审总览（方案 B）",
        "",
        f"- **处理集数**：{len(all_reports)} 集",
        f"- **总视觉抽帧压缩**：`{total_naive}` 张 (0.5s 全帧) → **`{total_kf}` 张**（减少 **{total_red}%**）",
        "",
        "| 集数 | 时长 | 0.5s帧→关键帧 | OCR命中 | 异常音频切片 | 四角疑点 | 耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_reports:
        fs = r["frame_stats"]
        c_cnt = len(r["corners"].get("static_suspects", [])) + len(r["corners"].get("corner_ocr_hits", []))
        a_cnt = len(r["audio"].get("suspect_clips", []))
        summary_lines.append(
            f"| {r['episode']} | {fmt_mmss(r['duration_seconds'])} | "
            f"{fs['uniform_0_5s_frames']} → **{fs['keyframes_selected']}** (-{fs['reduction_percent']}%) | "
            f"{len(r['ocr']['text_hits'])} | {a_cnt} | {c_cnt} | {r['elapsed_seconds']}s |"
        )
    (out_root / "SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def cmd_zoom(args: argparse.Namespace) -> None:
    """按需对疑点时间窗做 0.1s 加密抽帧，可选输出 3x3 原尺寸局部裁切（绝不整剧瞎跑）。"""
    video = Path(args.video).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.end <= args.start or args.interval <= 0:
        raise SystemExit("时间范围或间隔参数无效")
    count = int(math.ceil((args.end - args.start) / args.interval))
    extracted = []
    for i in range(count + 1):
        t = round(args.start + i * args.interval, 3)
        if t > args.end + 1e-6:
            break
        p = out_dir / f"zoom_{i+1:03d}_{t:08.3f}s.jpg"
        extract_single_frame(video, t, p)
        entry = {"time": t, "timecode": fmt_tc(t), "file": str(p), "crops": []}
        if args.crops:
            crop_dir = out_dir / f"crops_{i+1:03d}_{t:08.3f}s"
            crop_dir.mkdir(exist_ok=True)
            with Image.open(p) as im:
                w, h = im.size
                tw, th = round(w * 0.5), round(h * 0.5)
                xs = [0, round((w - tw) / 2), w - tw]
                ys = [0, round((h - th) / 2), h - th]
                yn, xn = ("top", "mid", "bot"), ("left", "center", "right")
                for yi, y in enumerate(ys):
                    for xi, x in enumerate(xs):
                        cp = crop_dir / f"{yn[yi]}_{xn[xi]}.jpg"
                        im.crop((x, y, x + tw, y + th)).save(cp, quality=94)
                        entry["crops"].append(str(cp))
        extracted.append(entry)
    print(json.dumps({"count": len(extracted), "out": str(out_dir), "frames": extracted}, ensure_ascii=False, indent=2))


def cmd_annotate(args: argparse.Namespace) -> None:
    box = [float(v.strip()) for v in args.box.split(",")]
    if len(box) != 4:
        raise SystemExit("--box 必须为 x1,y1,x2,y2 四个数值")
    draw_red_box(Path(args.image).expanduser().resolve(), box, Path(args.out).expanduser().resolve(), label=args.label)
    print(f"ANNOTATE_OK {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="方案 B 视频审核本地免费漏斗工具")
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="对单集视频或整剧目录执行 0-token 本地漏斗预处理")
    p_run.add_argument("input", help="单集视频文件或包含多集视频的目录")
    p_run.add_argument("--out", required=True, help="输出目录")
    p_run.add_argument("--langs", default="en-US,es-ES,pt-BR,zh-Hans", help="Vision OCR 语言列表")
    p_run.add_argument("--whisper-lang", default="auto", help="Whisper 语言代码（如 es/en/pt/zh/auto）")
    p_run.add_argument("--whisper-model", default=str(DEFAULT_WHISPER_MODEL), help="ggml whisper 模型路径")
    p_run.add_argument("--scene-threshold", type=float, default=0.20, help="ffmpeg 镜头切点阈值（默认 0.20）")
    p_run.add_argument("--max-static-gap", type=float, default=3.0, help="长静止镜头保底抽帧间隔（秒，默认 3.0）")
    p_run.add_argument("--max-extra-frames", type=int, default=20, help="单集同镜头动作/肤色/鲜红防漏补抽上限（默认 20）")
    p_run.add_argument("--ocr-interval", type=float, default=0.5, help="本地 OCR/四角检测采样间隔（秒，默认 0.5）")
    p_run.add_argument("--skip-audio", action="store_true", help="跳过本地音频转写")
    p_run.add_argument("--keep-temp", action="store_true", help="保留全部 0.5s 临时扫描帧")
    p_run.set_defaults(func=cmd_run)

    p_zoom = sub.add_parser("zoom", help="仅对疑点时间窗做 0.1s 加密抽帧及可选 3x3 局部裁切")
    p_zoom.add_argument("video", help="视频路径")
    p_zoom.add_argument("--start", type=float, required=True)
    p_zoom.add_argument("--end", type=float, required=True)
    p_zoom.add_argument("--interval", type=float, default=0.1)
    p_zoom.add_argument("--crops", action="store_true", help="同时生成 3x3 重叠原尺寸局部图")
    p_zoom.add_argument("--out", required=True)
    p_zoom.set_defaults(func=cmd_zoom)

    p_ann = sub.add_parser("annotate", help="在原图上按坐标绘制红框证据图")
    p_ann.add_argument("image", help="原图路径")
    p_ann.add_argument("--box", required=True, help="x1,y1,x2,y2（支持 0..1 归一化或像素坐标）")
    p_ann.add_argument("--label", default="", help="可选红框标签")
    p_ann.add_argument("--out", required=True, help="输出路径")
    p_ann.set_defaults(func=cmd_annotate)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
