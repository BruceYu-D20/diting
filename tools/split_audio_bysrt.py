"""
split_longaudio_by_srt.py

处理现场提供的audio-srt数据
1. 遍历指定目录下所有文件夹下的所有 MP4 和 SRT 文件。
2. 将指定目录下的 MP4 和 SRT 文件按字幕时间段切分成小音频文件。
3. 存成change_audio2array.py脚本需要的格式

用法：
    python audio_srt_process.py <input_file_path> <output_path>

示例：
    python audio_srt_process.py /data/20160601 /data/output 

每个子文件夹下，字幕文件(.srt)根据文件名匹配音频文件(.mp4)，
名字除后缀外相同，如 1.srt 对应 1.mp4
"""

from __future__ import annotations

import os
import re
import csv
import json
import uuid
import subprocess
import shutil
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from util.utils import normalize_arabic_text, sanitize_and_quantize_segments

# --- 配置 ---
AUDIO_LAUNG = 'ar'
OUTPUT_DATE = "20260710"  # 硬编码的输出日期目录名
# CSV 第一列路径前缀,最后会拼成/data1/asr_datasets_origin/cus_0601/{AUDIO_LAUNG}/{OUTPUT_DATE}/小文件名字
CSV_PATH_PREFIX = "/data1/asr_datasets_origin/cus_0710"

def srt_time_to_ffmpeg(srt_time: str) -> str:
    """将 SRT 时间格式 (HH:MM:SS,mmm) 转为 ffmpeg 可用格式 (HH:MM:SS.mmm)"""
    return srt_time.replace(",", ".")

def srt_time_to_seconds(srt_time) -> float:
    if isinstance(srt_time, (int, float)):
        return float(srt_time)
    normalized = str(srt_time).strip().replace(",", ".")
    parts = normalized.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)
    return float(normalized)


def seconds_to_ffmpeg_time(seconds: float) -> str:
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    hours, remainder = divmod(total_ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def group_srt_segments(segments: list[dict], min_duration: float = 15.0, max_duration: float = 28.0) -> list[dict]:
    effective_max = min(float(max_duration), 30.0)
    valid_segments = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        text = normalize_arabic_text(seg.get("text", ""))
        if not text:
            continue
        try:
            seg_start = srt_time_to_seconds(seg["start"])
            seg_end = srt_time_to_seconds(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        duration = seg_end - seg_start
        if duration <= 0 or duration > effective_max:
            continue
        valid_segments.append((seg_start, seg_end, text))

    windows = []

    def _flush(window_items):
        if not window_items:
            return
        window_start = window_items[0][0]
        window_end = window_items[-1][1]
        rel_segments = [
            {
                "start": start - window_start,
                "end": end - window_start,
                "text": text,
            }
            for start, end, text in window_items
        ]
        rel_cleaned = sanitize_and_quantize_segments(
            rel_segments, max_duration=min(30.0, window_end - window_start)
        )
        if not rel_cleaned:
            return
        windows.append({
            "window_start": round(window_start, 3),
            "window_end": round(window_end, 3),
            "duration": round(window_end - window_start, 3),
            "sentence": " ".join(s["text"] for s in rel_cleaned),
            "segments": rel_cleaned,
        })

    current_window = []
    current_window_start = None
    for seg_start, seg_end, text in valid_segments:
        if not current_window:
            current_window = [(seg_start, seg_end, text)]
            current_window_start = seg_start
        elif seg_end - current_window_start <= effective_max:
            current_window.append((seg_start, seg_end, text))
        else:
            _flush(current_window)
            current_window = [(seg_start, seg_end, text)]
            current_window_start = seg_start
    _flush(current_window)
    return windows

_SRT_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SRT_SPEAKER_MARKER_RE = re.compile(r"(?:>{2,}|^\s*>\s*)")
_SRT_BRACKET_NOTE_RE = re.compile(r"\[[^\]]*\]")
_SRT_MUSIC_NOTE_RE = re.compile(r"[♪♫♬]+")


def normalize_sentence(text):
    if text is None:
        return ""
    text = str(text)
    text = _SRT_HTML_TAG_RE.sub(" ", text)
    text = _SRT_SPEAKER_MARKER_RE.sub(" ", text)
    text = _SRT_BRACKET_NOTE_RE.sub(" ", text)
    text = _SRT_MUSIC_NOTE_RE.sub(" ", text)
    return normalize_arabic_text(text)

def parse_srt(srt_path: str) -> list[dict]:
    """
    解析 SRT 字幕文件，返回字幕段列表。

    每个字幕段包含:
        index: 序号
        start: 开始时间 (原始格式, 如 "00:00:03,000")
        end:   结束时间
        text:  字幕文本（多行合并，用空格连接）
    """
    segments = []
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # SRT 条目之间用空行分隔
    blocks = re.split(r"\n\s*\n", content)

    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) < 2:
            continue

        # 第一行：序号
        index_line = lines[0].strip()
        # 第二行：时间范围
        time_line = lines[1].strip()
        # 剩余行：字幕文本
        text_lines = lines[2:]

        time_match = re.match(
            r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
            time_line,
        )
        if not time_match:
            continue

        cleaned_lines = [normalize_sentence(t) for t in text_lines if t.strip()]
        cleaned_text = " ".join(part for part in cleaned_lines if part)
        if not cleaned_text:
            continue

        segments.append(
            {
                "index": int(index_line) if index_line.isdigit() else index_line,
                "start": time_match.group(1),
                "end": time_match.group(2),
                "text": cleaned_text,
            }
        )

    return segments


def get_sample_rate(wav_path: str) -> int:
    """使用 ffprobe 获取 WAV 文件的采样率"""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return int(result.stdout.strip())


def convert_mp4_to_wav(mp4_path: str, wav_path: str, target_rate: int = 16000) -> None:
    """
    将 MP4 转为 WAV，并确保采样率为 target_rate。

    直接一步到位：用 ffmpeg 提取音频并重采样到目标采样率。
    """
    cmd = [
        "ffmpeg",
        "-y",  # 覆盖已存在文件
        "-i", mp4_path,
        "-vn",  # 不要视频
        "-acodec", "pcm_s16le",  # 16-bit PCM
        "-ar", str(target_rate),  # 采样率
        "-ac", "1",  # 单声道
        wav_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def split_audio(wav_path: str, start: str, end: str, output_path: str) -> None:
    """
    从 wav_path 切分出 [start, end] 时间段到 output_path。

    start/end 为 SRT 格式 (HH:MM:SS,mmm)，自动转为 ffmpeg 格式。
    """
    start_ffmpeg = srt_time_to_ffmpeg(start)
    end_ffmpeg = srt_time_to_ffmpeg(end)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", wav_path,
        "-ss", start_ffmpeg,
        "-to", end_ffmpeg,
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def generate_uuid_filename() -> str:
    """生成去掉特殊符号的 UUID 文件名（只保留 hex 字符，不含横杠）"""
    return uuid.uuid4().hex + ".wav"


def main(input_file_path: str, output_path: str, merge_timestamps: bool = False, min_duration: float = 15.0, max_duration: float = 28.0):
    """
    主流程：

    1. 遍历 input_file_path 下的所有子文件夹
    2. 在每个子文件夹中，按基础名匹配 .mp4 和 .srt 文件
    3. 将 MP4 转为 16000Hz 单声道 WAV
    4. 按 SRT 字幕时间段切分音频（merge_timestamps=True 时按时间窗口合并切分）
    5. 切分的小音频用 UUID 命名，存入 output_path/ar/{OUTPUT_DATE}/
    6. 默认生成 CSV；merge_timestamps=True 时生成 JSONL 标注
    """

    # --- 准备输出目录 ---
    output_audio_dir = os.path.join(output_path, "ar", OUTPUT_DATE)
    os.makedirs(output_audio_dir, exist_ok=True)

    csv_path = os.path.join(
        output_path, AUDIO_LAUNG, f"audio_{OUTPUT_DATE}_{OUTPUT_DATE}.csv"
    )
    jsonl_path = os.path.join(
        output_path, AUDIO_LAUNG, f"audio_{OUTPUT_DATE}_{OUTPUT_DATE}.jsonl"
    )

    # 确保 ffmpeg 和 ffprobe 可用
    if not shutil.which("ffmpeg"):
        print("[ERROR] ffmpeg not found in PATH", file=sys.stderr)
        sys.exit(1)
    if not shutil.which("ffprobe"):
        print("[ERROR] ffprobe not found in PATH", file=sys.stderr)
        sys.exit(1)

    # --- 收集所有子文件夹 ---
    if not os.path.isdir(input_file_path):
        print(f"[ERROR] input_file_path is not a directory: {input_file_path}", file=sys.stderr)
        sys.exit(1)

    subdirs = [
        os.path.join(input_file_path, d)
        for d in os.listdir(input_file_path)
        if os.path.isdir(os.path.join(input_file_path, d))
    ]
    subdirs.sort()

    if not subdirs:
        print(f"[WARN] No subdirectories found under {input_file_path}")
        return

    # --- 收集所有 (mp4, srt) 配对 ---
    all_pairs = []  # [(mp4_path, srt_path, subdir), ...]
    for subdir in subdirs:
        files = os.listdir(subdir)
        mp4_files = {os.path.splitext(f)[0]: f for f in files if f.lower().endswith(".mp4")}
        srt_files = {os.path.splitext(f)[0]: f for f in files if f.lower().endswith(".srt")}

        common_bases = sorted(set(mp4_files.keys()) & set(srt_files.keys()))
        for base in common_bases:
            mp4_path = os.path.join(subdir, mp4_files[base])
            srt_path = os.path.join(subdir, srt_files[base])
            # 跳过空 MP4 文件
            if os.path.getsize(mp4_path) == 0:
                print(f"[SKIP] Empty MP4 file: {mp4_path}")
                continue
            all_pairs.append((mp4_path, srt_path, subdir))

    print(f"Found {len(all_pairs)} (mp4, srt) pairs across {len(subdirs)} subdirectories.")

    # --- 逐对处理 ---
    csv_rows = []
    jsonl_rows = []

    for idx, (mp4_path, srt_path, subdir) in enumerate(all_pairs, start=1):
        base_name = os.path.splitext(os.path.basename(mp4_path))[0]
        subdir_name = os.path.basename(subdir)
        print(f"[{idx}/{len(all_pairs)}] Processing {subdir_name}/{base_name} ...")

        # 1) 解析 SRT
        try:
            segments = parse_srt(srt_path)
        except Exception as e:
            print(f"  [ERROR] Failed to parse SRT: {srt_path} — {e}", file=sys.stderr)
            continue

        if not segments:
            print(f"  [WARN] No segments in SRT: {srt_path}")
            continue

        # 2) 将 MP4 转为临时 WAV（放在输出目录下避免污染源目录）
        temp_wav = os.path.join(output_audio_dir, f"_temp_{base_name}_{uuid.uuid4().hex[:8]}.wav")
        try:
            convert_mp4_to_wav(mp4_path, temp_wav, target_rate=16000)
        except subprocess.CalledProcessError as e:
            print(f"  [ERROR] Failed to convert MP4 to WAV: {mp4_path} — {e.stderr}", file=sys.stderr)
            continue

        # 3) 验证采样率
        try:
            actual_rate = get_sample_rate(temp_wav)
            if actual_rate != 16000:
                print(f"  [WARN] Sample rate is {actual_rate}, expected 16000. Re-encoding...")
                # 重新编码到 16000
                temp_wav2 = temp_wav + ".resampled.wav"
                cmd = [
                    "ffmpeg", "-y",
                    "-i", temp_wav,
                    "-acodec", "pcm_s16le",
                    "-ar", "16000",
                    "-ac", "1",
                    temp_wav2,
                ]
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                os.replace(temp_wav2, temp_wav)
        except Exception as e:
            print(f"  [ERROR] Failed to check sample rate: {e}", file=sys.stderr)
            # 继续处理，convert_mp4_to_wav 已经指定了 16000

        # 4) 按单句或时间窗口切分
        extracted_count = 0
        if merge_timestamps:
            windows = group_srt_segments(
                segments, min_duration=min_duration, max_duration=max_duration
            )
            for w in windows:
                seg_filename = generate_uuid_filename()
                seg_path = os.path.join(output_audio_dir, seg_filename)
                start_time = seconds_to_ffmpeg_time(w["window_start"])
                end_time = seconds_to_ffmpeg_time(w["window_end"])
                try:
                    split_audio(temp_wav, start_time, end_time, seg_path)
                except subprocess.CalledProcessError as e:
                    print(
                        f"  [ERROR] Failed to split window {start_time} --> {end_time} — {e.stderr}",
                        file=sys.stderr,
                    )
                    if os.path.exists(seg_path):
                        os.remove(seg_path)
                    continue
                csv_full_path = os.path.join(CSV_PATH_PREFIX, AUDIO_LAUNG, OUTPUT_DATE, seg_filename)
                jsonl_rows.append({
                    "path": csv_full_path,
                    "sentence": w["sentence"],
                    "locale": AUDIO_LAUNG,
                    "has_timestamps": True,
                    "segments": w["segments"],
                })
                extracted_count += 1
        else:
            for seg in segments:
                seg_filename = generate_uuid_filename()
                seg_path = os.path.join(output_audio_dir, seg_filename)

                try:
                    split_audio(temp_wav, seg["start"], seg["end"], seg_path)
                except subprocess.CalledProcessError as e:
                    print(
                        f"  [ERROR] Failed to split segment {seg['index']}: "
                        f"{seg['start']} --> {seg['end']} — {e.stderr}",
                        file=sys.stderr,
                    )
                    # 尝试删除可能的不完整文件
                    if os.path.exists(seg_path):
                        os.remove(seg_path)
                    continue

                # CSV 行
                csv_full_path = os.path.join(CSV_PATH_PREFIX, AUDIO_LAUNG, OUTPUT_DATE, seg_filename)
                csv_rows.append((csv_full_path, seg["text"]))
                extracted_count += 1

        # 5) 清理临时 WAV
        try:
            os.remove(temp_wav)
        except OSError:
            pass

        print(f"  Done: {extracted_count} segments extracted.")

    # --- 写入标注文件 ---
    if merge_timestamps:
        os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for row in jsonl_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        total_count = len(jsonl_rows)
        manifest_path = jsonl_path
        manifest_label = "JSONL output"
    else:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            for row in csv_rows:
                writer.writerow(row)
        total_count = len(csv_rows)
        manifest_path = csv_path
        manifest_label = "CSV output"

    print(f"\n{'='*60}")
    print(f"All done!")
    print(f"  Total segments: {total_count}")
    print(f"  Audio output:   {output_audio_dir}")
    print(f"  {manifest_label}:     {manifest_path}")


if __name__ == "__main__":

    input_file_path = 'E:/1.工作/2.ASR/asr数据/customer_data_process/20160601'
    output_path = 'E:/1.工作/2.ASR/asr数据/customer_data_process'

    main(input_file_path, output_path)
