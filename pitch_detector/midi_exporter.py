"""
MIDI 导出模块：将量化后的音符段导出为标准 MIDI 文件 (.mid)
默认 tempo 120 BPM，velocity 基于置信度。
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np


def export_midi(
    filepath: Union[str, Path],
    notes: list[dict],
    tempo: int = 120,
    confidence: Optional[np.ndarray] = None,
) -> Path:
    """
    将音符列表导出为 MIDI 文件。

    Args:
        filepath: 输出 .mid 文件路径
        notes: 音符段列表，每项含 start_time, end_time, midi, avg_freq
        tempo: BPM (默认 120)
        confidence: 可选逐帧置信度数组（用于 velocity 映射）

    Returns:
        输出路径
    """
    import mido

    filepath = Path(filepath)

    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # 设置 tempo（微秒每拍）
    us_per_beat = mido.bpm2tempo(tempo)
    track.append(mido.MetaMessage('set_tempo', tempo=us_per_beat, time=0))

    # 时间基准：ticks per beat
    ticks_per_beat = 480
    mid.ticks_per_beat = ticks_per_beat
    seconds_per_tick = 60.0 / (tempo * ticks_per_beat)

    # 按 start_time 排序
    sorted_notes = sorted(notes, key=lambda n: n["start_time"])

    # 收集所有事件（note_on + note_off），按 absolute_seconds 排序
    events = []
    for i, note in enumerate(sorted_notes):
        midi_val = int(note["midi"])
        if midi_val < 0 or midi_val > 127:
            continue
        velocity = 80
        if confidence is not None and len(confidence) > 0:
            # 粗略：取音符中点附近的置信度
            vel = max(40, min(127, int(np.clip(float(note.get("avg_freq", 0)) / 10, 0, 1) * 90 + 40)))
            velocity = vel

        events.append({
            "type": "note_on",
            "time_sec": note["start_time"],
            "note": midi_val,
            "velocity": velocity,
        })
        events.append({
            "type": "note_off",
            "time_sec": note["end_time"],
            "note": midi_val,
            "velocity": 0,
        })

    events.sort(key=lambda e: e["time_sec"])

    # 转为 MIDI ticks
    last_tick = 0
    for ev in events:
        abs_tick = int(ev["time_sec"] / seconds_per_tick)
        delta = max(0, abs_tick - last_tick)
        last_tick = abs_tick

        if ev["type"] == "note_on":
            track.append(mido.Message('note_on', note=ev["note"],
                                      velocity=ev["velocity"], time=delta))
        else:
            track.append(mido.Message('note_off', note=ev["note"],
                                      velocity=0, time=delta))

    # 文件结束
    track.append(mido.MetaMessage('end_of_track', time=0))

    mid.save(str(filepath))
    return filepath
