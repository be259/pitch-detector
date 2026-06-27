"""
乐句分割模块：将连续音高数据按「断句」切分为乐句。
支持两种模式：
  1. auto  — 静音间隔自动断句
  2. lyrics — 用户提供歌词时间轴文件精确切分
"""

import re
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


def segment_by_silence(
    time_s: np.ndarray,
    f0_smooth: np.ndarray,
    min_silence_gap: float = 0.5,
    min_phrase_duration: float = 0.3,
) -> list[dict]:
    """
    通过静音间隔自动切分乐句。

    逻辑：
      - 遍历逐帧 f0，f0 == 0 视为静音
      - 连续静音 >= min_silence_gap 秒 → 分隔点
      - 连续非静音 >= min_phrase_duration 秒 → 一个乐句

    Args:
        time_s: 逐帧时间数组
        f0_smooth: 平滑后的 F0 数组（0 = 静音）
        min_silence_gap: 判定断句的最短静音间隔 (秒)
        min_phrase_duration: 最短乐句时长 (秒)，短于此值的忽略

    Returns:
        [{"index": 1, "start_time": 0.0, "end_time": 2.5, "duration_s": 2.5,
          "min_midi": 60, "max_midi": 72, "avg_midi": 65.3,
          "min_note": "C4", "max_note": "C5",
          "min_freq": 261.6, "max_freq": 523.3, "avg_freq": 349.2,
          "note_count": 8, "lyric": ""}, ...]
    """
    from .note_quantizer import freq_to_midi, midi_to_note_name

    if len(f0_smooth) == 0:
        return []

    hop_duration = (time_s[1] - time_s[0]) if len(time_s) > 1 else 0.016
    voiced = f0_smooth > 0

    # 标记连续静音段的边界（帧索引）
    silence_frames = int(min_silence_gap / hop_duration)

    phrases = []
    i = 0
    phrase_idx = 0

    while i < len(voiced):
        # 跳过静音
        if not voiced[i]:
            i += 1
            continue

        # 找到当前有声段的结束位置
        start_i = i
        while i < len(voiced) and voiced[i]:
            i += 1
        end_i = i

        duration = (end_i - start_i) * hop_duration
        if duration < min_phrase_duration:
            continue

        # 检查与下一个有声段的间隔
        gap_frames = 0
        j = i
        while j < len(voiced) and not voiced[j]:
            gap_frames += 1
            j += 1

        # 如果间隔不够长（不算断句），合并到当前段
        if gap_frames < silence_frames and j < len(voiced):
            # 继续读入下一段
            while j < len(voiced) and voiced[j]:
                j += 1
            end_i = j
            i = j
            duration = (end_i - start_i) * hop_duration
        else:
            i = j if j < len(voiced) else len(voiced)

        if duration < min_phrase_duration:
            continue

        # 提取当前乐句内的音符数据
        seg_f0 = f0_smooth[start_i:end_i]
        seg_f0_voiced = seg_f0[seg_f0 > 0]

        if len(seg_f0_voiced) == 0:
            continue

        seg_midi = freq_to_midi(seg_f0_voiced)
        seg_midi = seg_midi[seg_midi >= 0]

        min_midi = float(np.min(seg_midi))
        max_midi = float(np.max(seg_midi))
        avg_midi = float(np.median(seg_midi))

        min_freq = float(np.min(seg_f0_voiced))
        max_freq = float(np.max(seg_f0_voiced))
        avg_freq = float(np.median(seg_f0_voiced))

        # 统计该乐句内的音符段数（粗略：半音跳变计数）
        midi_continuous = freq_to_midi(seg_f0)
        voiced_mask = midi_continuous >= 0
        note_count = 0
        ki = 0
        while ki < len(midi_continuous):
            if not voiced_mask[ki]:
                ki += 1
                continue
            start_midi = midi_continuous[ki]
            while ki < len(midi_continuous) and voiced_mask[ki] and abs(midi_continuous[ki] - start_midi) <= 0.5:
                ki += 1
            note_count += 1

        phrase_idx += 1
        phrases.append({
            "index": phrase_idx,
            "start_time": round(float(time_s[start_i]), 3),
            "end_time": round(float(time_s[min(end_i, len(time_s) - 1)]), 3),
            "duration_s": round(duration, 3),
            "min_midi": round(min_midi),
            "max_midi": round(max_midi),
            "avg_midi": round(avg_midi),
            "min_note": midi_to_note_name(min_midi),
            "max_note": midi_to_note_name(max_midi),
            "min_freq": round(min_freq, 1),
            "max_freq": round(max_freq, 1),
            "avg_freq": round(avg_freq, 1),
            "note_count": note_count,
            "lyric": "",
        })

    return phrases


def parse_lyrics_timeline(filepath: Union[str, Path]) -> list[dict]:
    """
    解析歌词时间轴文件。

    支持格式（每行一种）：
      [00:01.92] 当伍佰对你清唱泪桥时
      [01:23.456]歌词文本
      00:01.92 歌词文本
      1.92 歌词文本（纯秒数）

    Returns:
        [{"start_time": 1.92, "lyric": "当伍佰对你清唱泪桥时"}, ...]
        自动推断 end_time = 下一句的 start_time
    """
    filepath = Path(filepath)
    lines = filepath.read_text(encoding="utf-8").strip().split("\n")

    segments = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 尝试匹配 [MM:SS.ms] 或 MM:SS.ms 或 纯秒数
        match = re.match(
            r'(?:\[)?(\d{1,3}:)?(\d{1,2}(?:\.\d+)?)(?:\])?\s*(.*)',
            line,
        )
        if not match:
            continue

        minutes_str = match.group(1)
        seconds_str = match.group(2)
        lyric = match.group(3).strip()

        if minutes_str:
            minutes = int(minutes_str.replace(":", ""))
            seconds = float(seconds_str)
            start_time = minutes * 60 + seconds
        else:
            start_time = float(seconds_str)

        segments.append({
            "start_time": round(start_time, 3),
            "lyric": lyric,
        })

    # 推断 end_time
    for i in range(len(segments)):
        if i + 1 < len(segments):
            segments[i]["end_time"] = segments[i + 1]["start_time"]
        else:
            segments[i]["end_time"] = None  # 最后一句需要外部填充

    return segments


def segment_by_lyrics(
    time_s: np.ndarray,
    f0_smooth: np.ndarray,
    lyrics_file: Union[str, Path],
    total_duration: Optional[float] = None,
) -> list[dict]:
    """
    按歌词时间轴切分乐句。

    Args:
        time_s: 逐帧时间数组
        f0_smooth: 平滑后的 F0
        lyrics_file: 歌词时间轴文件路径
        total_duration: 音频总时长（用于填充最后一句的 end_time）

    Returns:
        与 segment_by_silence 相同结构的短语列表，附加 lyric 字段
    """
    from .note_quantizer import freq_to_midi, midi_to_note_name

    segments = parse_lyrics_timeline(lyrics_file)

    # 填充最后一句的 end_time
    if segments and segments[-1]["end_time"] is None:
        if total_duration is not None:
            segments[-1]["end_time"] = round(total_duration, 3)
        else:
            segments[-1]["end_time"] = round(float(time_s[-1]), 3)

    hop_duration = (time_s[1] - time_s[0]) if len(time_s) > 1 else 0.016

    phrases = []
    for seg in segments:
        t_start = seg["start_time"]
        t_end = seg["end_time"]

        start_idx = int(t_start / hop_duration)
        end_idx = int(t_end / hop_duration)

        start_idx = max(0, min(start_idx, len(f0_smooth) - 1))
        end_idx = max(0, min(end_idx, len(f0_smooth)))

        seg_f0 = f0_smooth[start_idx:end_idx]
        seg_f0_voiced = seg_f0[seg_f0 > 0]

        if len(seg_f0_voiced) == 0:
            phrases.append({
                "index": len(phrases) + 1,
                "start_time": t_start,
                "end_time": t_end,
                "duration_s": round(t_end - t_start, 3),
                "min_midi": 0,
                "max_midi": 0,
                "avg_midi": 0,
                "min_note": "Silence",
                "max_note": "Silence",
                "min_freq": 0.0,
                "max_freq": 0.0,
                "avg_freq": 0.0,
                "note_count": 0,
                "lyric": seg["lyric"],
            })
            continue

        seg_midi = freq_to_midi(seg_f0_voiced)
        seg_midi = seg_midi[seg_midi >= 0]

        min_midi = float(np.min(seg_midi))
        max_midi = float(np.max(seg_midi))
        avg_midi = float(np.median(seg_midi))

        min_freq = float(np.min(seg_f0_voiced))
        max_freq = float(np.max(seg_f0_voiced))
        avg_freq = float(np.median(seg_f0_voiced))

        phrases.append({
            "index": len(phrases) + 1,
            "start_time": t_start,
            "end_time": t_end,
            "duration_s": round(t_end - t_start, 3),
            "min_midi": round(min_midi),
            "max_midi": round(max_midi),
            "avg_midi": round(avg_midi),
            "min_note": midi_to_note_name(min_midi),
            "max_note": midi_to_note_name(max_midi),
            "min_freq": round(min_freq, 1),
            "max_freq": round(max_freq, 1),
            "avg_freq": round(avg_freq, 1),
            "note_count": sum(1 for _ in seg_f0_voiced),
            "lyric": seg["lyric"],
        })

    return phrases
