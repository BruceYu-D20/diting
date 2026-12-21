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
import uuid
import subprocess
import shutil
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from util.utils import normalize_arabic_text

# --- 配置 ---
AUDIO_LAUNG = 'ar'
OUTPUT_DATE = "20260630"  # 硬编码的输出日期目录名
# CSV 第一列路径前缀,最后会拼成/data1/asr_datasets_origin/cus_0601/{AUDIO_LAUNG}/{OUTPUT_DATE}/小文件名字
CSV_PATH_PREFIX = "/data1/asr_datasets_origin/cus_0601"


def srt_time_to_ffmpeg(srt_time: str) -> str:
    """将 SRT 时间格式 (HH:MM:SS,mmm) 转为 ffmpeg 可用格式 (HH:MM:SS.mmm)"""
    return srt_time.replace(",", ".")

def normalize_sentence(text):
    if text is None:
        text = ""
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

        segments.append(
            {
                "index": int(index_line) if index_line.isdigit() else index_line,
                "start": time_match.group(1),
                "end": time_match.group(2),
                "text": " ".join(normalize_sentence(t) for t in text_lines if t.strip()),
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


def main(input_file_path: str, output_path: str):
    """
    主流程：

    1. 遍历 input_file_path 下的所有子文件夹
    2. 在每个子文件夹中，按基础名匹配 .mp4 和 .srt 文件
    3. 将 MP4 转为 16000Hz 单声道 WAV
    4. 按 SRT 字幕时间段切分音频
    5. 切分的小音频用 UUID 命名，存入 output_path/ar/{OUTPUT_DATE}/
    6. 生成 CSV 文件：output_path/ar/audio_{OUTPUT_DATE}_{OUTPUT_DATE}.csv
    """

    # --- 准备输出目录 ---
    output_audio_dir = os.path.join(output_path, "ar", OUTPUT_DATE)
    os.makedirs(output_audio_dir, exist_ok=True)

    csv_path = os.path.join(
        output_path, AUDIO_LAUNG, f"audio_{OUTPUT_DATE}_{OUTPUT_DATE}.csv"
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

        # 4) 逐段切分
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

        # 5) 清理临时 WAV
        try:
            os.remove(temp_wav)
        except OSError:
            pass

        print(f"  Done: {len(segments)} segments extracted.")

    # --- 写入 CSV ---
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        for row in csv_rows:
            writer.writerow(row)

    print(f"\n{'='*60}")
    print(f"All done!")
    print(f"  Total segments: {len(csv_rows)}")
    print(f"  Audio output:   {output_audio_dir}")
    print(f"  CSV output:     {csv_path}")


if __name__ == "__main__":

    input_file_path = 'E:/1.工作/2.ASR/asr数据/customer_data_process/20160601'
    output_path = 'E:/1.工作/2.ASR/asr数据/customer_data_process'

    main(input_file_path, output_path)
