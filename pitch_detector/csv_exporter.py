"""
CSV 导出模块：将音高分析结果导出为 CSV 文件。
"""

import csv
from pathlib import Path
from typing import Optional, Tuple, Union, Union

import numpy as np


def export_frame_csv(
    filepath: Union[str, Path],
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    midi: Optional[np.ndarray] = None,
) -> Path:
    """
    导出逐帧 CSV：每行一帧，包含时间、频率、置信度、MIDI。

    CSV 列：
        time_sec, frequency_hz, confidence, midi, note_name
    """
    filepath = Path(filepath)
    if midi is None:
        from .note_quantizer import freq_to_midi
        midi = freq_to_midi(f0_hz)

    from .note_quantizer import midi_to_note_name

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_sec", "frequency_hz", "confidence", "midi", "note_name"])

        for t, freq, conf, m in zip(time_s, f0_hz, confidence, midi):
            if m >= 0:
                writer.writerow([round(t, 4), round(freq, 2), round(conf, 3), round(m, 1), midi_to_note_name(m)])
            else:
                writer.writerow([round(t, 4), 0.0, round(conf, 3), -1, "Silence"])

    return filepath


def export_notes_csv(
    filepath: Union[str, Path],
    notes: list[dict],
) -> Path:
    """
    导出音符段 CSV：每行一个音符段。

    CSV 列：
        start_time, end_time, duration_ms, midi, note_name, avg_frequency_hz
    """
    filepath = Path(filepath)

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_time", "end_time", "duration_ms", "midi", "note_name", "avg_frequency_hz"])

        for note in notes:
            writer.writerow([
                note["start_time"],
                note["end_time"],
                note["duration_ms"],
                note["midi"],
                note["note"],
                note["avg_freq"],
            ])

    return filepath


def export_phrases_csv(
    filepath: Union[str, Path],
    phrases: list[dict],
) -> Path:
    """
    导出乐句 CSV：每行一个乐句（断句）。

    CSV 列：
        index, start_time, end_time, duration_s, 
        min_midi, max_midi, avg_midi, min_note, max_note,
        min_freq, max_freq, avg_freq, note_count, lyric
    """
    filepath = Path(filepath)

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index", "start_time", "end_time", "duration_s",
            "min_midi", "max_midi", "avg_midi",
            "min_note", "max_note",
            "min_freq_hz", "max_freq_hz", "avg_freq_hz",
            "note_count", "lyric",
        ])

        for p in phrases:
            writer.writerow([
                p.get("index", ""),
                p.get("start_time", ""),
                p.get("end_time", ""),
                p.get("duration_s", ""),
                p.get("min_midi", ""),
                p.get("max_midi", ""),
                p.get("avg_midi", ""),
                p.get("min_note", ""),
                p.get("max_note", ""),
                p.get("min_freq", ""),
                p.get("max_freq", ""),
                p.get("avg_freq", ""),
                p.get("note_count", ""),
                p.get("lyric", ""),
            ])

    return filepath


def export_unified_csv(
    filepath: Union[str, Path],
    notes: list[dict],
    phrases: Optional[list[dict]] = None,
) -> Path:
    """
    导出统一 CSV：notes 格式 + 按乐句空行分组 + 歌词列。

    CSV 列：
        start_time, end_time, duration_ms, midi, note_name, avg_frequency_hz, lyric

    每个乐句的最后一个音符后插入空行分隔。
    """
    filepath = Path(filepath)

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "start_time", "end_time", "duration_ms",
            "midi", "note_name", "avg_frequency_hz",
            "lyric",
        ])

        if not phrases:
            # 无乐句信息，直接输出所有音符，歌词空白
            for note in notes:
                writer.writerow([
                    note["start_time"], note["end_time"], note["duration_ms"],
                    note["midi"], note["note"], note["avg_freq"],
                    "",
                ])
            return filepath

        # 按乐句分组输出
        note_idx = 0
        for pi, phrase in enumerate(phrases):
            p_start = phrase["start_time"]
            p_end = phrase["end_time"]
            lyric = phrase.get("lyric", "")

            # 输出属于当前乐句的音符
            wrote_any = False
            while note_idx < len(notes):
                note = notes[note_idx]
                # 音符起点在乐句范围内
                if note["start_time"] >= p_end:
                    break
                if note["start_time"] >= p_start:
                    writer.writerow([
                        note["start_time"], note["end_time"], note["duration_ms"],
                        note["midi"], note["note"], note["avg_freq"],
                        lyric,
                    ])
                    wrote_any = True
                    note_idx += 1
                else:
                    # 音符在乐句之前（间隙），无歌词输出
                    writer.writerow([
                        note["start_time"], note["end_time"], note["duration_ms"],
                        note["midi"], note["note"], note["avg_freq"],
                        "",
                    ])
                    note_idx += 1

            # 乐句间空行
            if wrote_any and pi < len(phrases) - 1:
                writer.writerow([])

        # 输出最后乐句之后的剩余音符
        while note_idx < len(notes):
            note = notes[note_idx]
            writer.writerow([
                note["start_time"], note["end_time"], note["duration_ms"],
                note["midi"], note["note"], note["avg_freq"],
                "",
            ])
            note_idx += 1

    return filepath
