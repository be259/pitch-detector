"""
端到端音高识别流水线：音频 → F0 提取 → 音符量化 → CSV 导出 → 可视化
"""

from pathlib import Path
from typing import Optional, Tuple, Union, Union

import numpy as np

from .f0_extractor import load_audio, extract_f0, smooth_f0
from .note_quantizer import quantize_to_notes
from .csv_exporter import export_frame_csv, export_unified_csv
from .phrase_segmenter import segment_by_silence, segment_by_lyrics
from .midi_exporter import export_midi
from .visualizer import plot_pitch_contour, plot_midi_pianoroll


class PitchPipeline:
    """音高识别流水线"""

    def __init__(
        self,
        model_capacity: str = "full",
        hop_length: int = 256,
        fmin: float = 80.0,
        fmax: float = 1000.0,
        conf_threshold: float = 0.6,
    ):
        self.model_capacity = model_capacity
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
        self.conf_threshold = conf_threshold
        self.min_silence_gap = 0.5     # 自动断句：最短静音间隔
        self.min_phrase_duration = 0.3  # 自动断句：最短乐句时长
        self.lyrics_file = None         # 歌词时间轴文件路径

        # 结果缓存
        self.time_s: Optional[np.ndarray] = None
        self.f0_hz: Optional[np.ndarray] = None
        self.confidence: Optional[np.ndarray] = None
        self.f0_smooth: Optional[np.ndarray] = None
        self.notes: Optional[list[dict]] = None
        self.phrases: Optional[list[dict]] = None
        self.stats: Optional[dict] = None
        self.audio_duration: float = 0.0

    def process(self, audio_path: Union[str, Path]) -> "PitchPipeline":
        """处理音频文件，提取音高"""
        print(f"加载音频: {audio_path}")
        audio, sr = load_audio(str(audio_path), target_sr=16000)
        print(f"采样率: {sr} Hz, 时长: {len(audio)/sr:.2f}s")

        print(f"正在提取 F0 (模型: {self.model_capacity})...")
        self.time_s, self.f0_hz, self.confidence = extract_f0(
            audio, sr,
            hop_length=self.hop_length,
            fmin=self.fmin,
            fmax=self.fmax,
            model_capacity=self.model_capacity,
        )

        print("平滑处理...")
        self.f0_smooth = smooth_f0(self.f0_hz, self.confidence, self.conf_threshold)

        print("音符量化...")
        self.notes = quantize_to_notes(self.time_s, self.f0_smooth)

        voiced_frames = (self.f0_smooth > 0).sum()
        total_frames = len(self.f0_smooth)
        print(f"检测到 {len(self.notes)} 个音符段, "
              f"有声帧: {voiced_frames}/{total_frames} "
              f"({100*voiced_frames/total_frames:.1f}%)")

        # 乐句分割
        print("乐句分割...")
        if self.lyrics_file:
            total_dur = len(audio) / sr
            self.phrases = segment_by_lyrics(
                self.time_s, self.f0_smooth,
                self.lyrics_file, total_duration=total_dur,
            )
            print(f"按歌词切分为 {len(self.phrases)} 个乐句")
        else:
            self.phrases = segment_by_silence(
                self.time_s, self.f0_smooth,
                min_silence_gap=self.min_silence_gap,
                min_phrase_duration=self.min_phrase_duration,
            )
            print(f"自动切分为 {len(self.phrases)} 个乐句 (静音间隔 >= {self.min_silence_gap}s)")

        # 统计计算
        self._compute_stats()
        return self

    def _compute_stats(self):
        """计算统计摘要。"""
        from .note_quantizer import freq_to_midi, midi_to_note_name
        from collections import Counter

        voiced = self.f0_smooth > 0
        voiced_f0 = self.f0_smooth[voiced]
        voiced_time = self.time_s[voiced]
        total_dur = float(self.time_s[-1] - self.time_s[0])

        stats = {
            "total_duration_s": round(total_dur, 1),
            "voiced_ratio": round(voiced.sum() / len(self.f0_smooth) * 100, 1),
            "total_notes": len(self.notes),
            "total_phrases": len(self.phrases) if self.phrases else 0,
        }

        if len(voiced_f0) > 0:
            midi_vals = freq_to_midi(voiced_f0)
            midi_vals = midi_vals[midi_vals >= 0]

            if len(midi_vals) > 0:
                stats["min_midi"] = int(np.min(midi_vals))
                stats["max_midi"] = int(np.max(midi_vals))
                stats["min_note"] = midi_to_note_name(stats["min_midi"])
                stats["max_note"] = midi_to_note_name(stats["max_midi"])
                stats["avg_midi"] = round(float(np.median(midi_vals)), 1)
                stats["avg_note"] = midi_to_note_name(stats["avg_midi"])

                # 最频繁音符
                counter = Counter(int(round(m)) for m in midi_vals)
                most_common_midi, most_common_count = counter.most_common(1)[0]
                stats["most_freq_midi"] = most_common_midi
                stats["most_freq_note"] = midi_to_note_name(most_common_midi)
                stats["most_freq_count"] = most_common_count

                # 最长持续音符
                longest = max(self.notes, key=lambda n: n["duration_ms"]) if self.notes else None
                if longest:
                    stats["longest_note"] = longest["note"]
                    stats["longest_duration_ms"] = longest["duration_ms"]
                    stats["longest_start"] = longest["start_time"]

                # 平均音符时长
                stats["avg_note_duration_ms"] = round(
                    sum(n["duration_ms"] for n in self.notes) / len(self.notes), 1
                )

                # 音符密度（每秒音符数）
                stats["note_density"] = round(len(self.notes) / total_dur, 2)

                # 半音跨度
                stats["semitone_span"] = stats["max_midi"] - stats["min_midi"]

        self.stats = stats

    def export_all(self, output_dir: Union[str, Path], basename: Optional[str] = None):
        """导出所有结果：逐帧CSV + 音符CSV + 两张图"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if basename is None:
            basename = "pitch_output"

        # CSV
        frame_csv = output_dir / f"{basename}_frame.csv"
        export_frame_csv(frame_csv, self.time_s, self.f0_hz, self.confidence)
        print(f"逐帧 CSV → {frame_csv}")

        notes_csv = output_dir / f"{basename}_notes.csv"
        export_unified_csv(notes_csv, self.notes, self.phrases)
        print(f"统一 CSV → {notes_csv} ({len(self.notes)} 个音符, {len(self.phrases) if self.phrases else 0} 个乐句)")

        # 图表
        contour_png = output_dir / f"{basename}_contour.png"
        plot_pitch_contour(
            self.time_s, self.f0_smooth, self.confidence,
            notes=self.notes,
            phrases=self.phrases,
            title=f"Pitch Contour — {basename}",
            save_path=contour_png,
        )

        pianoroll_png = output_dir / f"{basename}_pianoroll.png"
        plot_midi_pianoroll(
            self.time_s, self.f0_smooth, self.confidence,
            notes=self.notes,
            phrases=self.phrases,
            title=f"MIDI Piano Roll — {basename}",
            save_path=pianoroll_png,
        )

        print(f"\n全部输出已保存到: {output_dir}/")

    def export_midi(self, output_dir: Union[str, Path], basename: str = "pitch_output"):
        """单独导出 MIDI 文件。"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        midi_path = output_dir / f"{basename}.mid"
        export_midi(midi_path, self.notes)
        print(f"MIDI → {midi_path}")
        return midi_path
