"""
音符量化模块：将连续 F0 频率曲线转为离散 MIDI 音符。
"""

import numpy as np


# A4 = 440 Hz = MIDI 69
A4_MIDI = 69
A4_FREQ = 440.0


def freq_to_midi(frequency: np.ndarray) -> np.ndarray:
    """
    频率 → MIDI 音符号（浮点数，支持微分音）

    midi = 69 + 12 * log2(f / 440)
    静音区域 (f <= 0) 输出 -1
    """
    midi = np.full_like(frequency, -1.0, dtype=np.float64)
    voiced = frequency > 0
    midi[voiced] = A4_MIDI + 12.0 * np.log2(frequency[voiced] / A4_FREQ)
    return midi


def midi_to_note_name(midi_number: float) -> str:
    """MIDI 数字 → 音名 + 八度 (如 C4, F#5)"""
    if midi_number < 0:
        return "Silence"
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    midi_int = int(round(midi_number))
    note_idx = midi_int % 12
    octave = midi_int // 12 - 1
    return f"{note_names[note_idx]}{octave}"


def quantize_to_notes(
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    min_duration_ms: float = 80.0,
) -> list[dict]:
    """
    将逐帧 F0 量化为离散音符序列。

    通过检测 F0 的显著变化（半音以上跳变）来确定音符边界，
    合并持续时间 >= min_duration_ms 的音符段。

    Returns:
        list of dict: [
            {"start_time": 0.0, "end_time": 0.5, "midi": 60, "note": "C4", "avg_freq": 261.63},
            ...
        ]
    """
    if len(f0_hz) == 0:
        return []

    midi_continuous = freq_to_midi(f0_hz)
    hop_duration = (time_s[1] - time_s[0]) if len(time_s) > 1 else 0.01
    voiced = midi_continuous >= 0

    notes = []
    i = 0
    while i < len(midi_continuous):
        if not voiced[i]:
            i += 1
            continue

        # 找到当前音符的结束位置
        start_i = i
        start_midi = midi_continuous[i]

        j = i + 1
        while j < len(midi_continuous):
            if not voiced[j]:
                break
            # 半音以上的跳变视为新音符
            if abs(midi_continuous[j] - start_midi) > 1.0:
                # 确认是否持续跳变（避免噪声）
                if j + 1 < len(midi_continuous) and voiced[j + 1]:
                    if abs(midi_continuous[j + 1] - start_midi) > 1.0:
                        break
                else:
                    break
            j += 1

        # 计算当前段的平均 MIDI
        segment_midi = midi_continuous[start_i:j]
        segment_freq = f0_hz[start_i:j]
        avg_midi = np.median(segment_midi[segment_midi >= 0])
        avg_freq = np.median(segment_freq[segment_freq > 0])

        duration_ms = (j - start_i) * hop_duration * 1000
        if duration_ms >= min_duration_ms:
            notes.append({
                "start_time": round(time_s[start_i], 3),
                "end_time": round(time_s[j - 1] + hop_duration, 3),
                "midi": round(avg_midi),
                "note": midi_to_note_name(avg_midi),
                "avg_freq": round(avg_freq, 2),
                "duration_ms": round(duration_ms, 1),
            })

        i = j

    return notes
