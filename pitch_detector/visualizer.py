"""
可视化模块：基于 matplotlib 绘制音高轮廓图。
"""

from pathlib import Path
from typing import Optional, Tuple, Union, Union

import matplotlib
matplotlib.use("Agg")  # 非交互后端，兼容 GUI 嵌入
import matplotlib.pyplot as plt
import numpy as np

# 中文兼容字体设置
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_pitch_contour(
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    notes: Optional[list[dict]] = None,
    phrases: Optional[list[dict]] = None,
    title: str = "Pitch Contour (音高轮廓)",
    save_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (16, 6),
    dpi: int = 120,
) -> plt.Figure:
    """
    绘制音高-时间曲线图。

    - 上方：F0 频率曲线（颜色表示置信度）
    - 音符段用彩色区域标注
    - 下方：音符标签

    Args:
        time_s: 时间轴 (秒)
        f0_hz: F0 频率 (Hz)
        confidence: 置信度 [0,1]
        notes: 量化音符列表 (可选)
        title: 图表标题
        save_path: 保存路径，None 则不保存
        figsize: 图像尺寸
        dpi: 分辨率

    Returns:
        matplotlib Figure 对象
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # F0 曲线，颜色随置信度
    f0_plot = f0_hz.copy()
    f0_plot[f0_plot <= 0] = np.nan

    # 使用置信度作为透明度
    alpha_values = np.clip(confidence, 0.3, 1.0)

    ax.scatter(time_s, f0_plot, c=confidence, cmap="plasma",
               s=2, alpha=0.7, edgecolors="none", vmin=0.4, vmax=1.0)
    ax.plot(time_s, f0_plot, linewidth=0.6, color="#333333", alpha=0.5)

    # 音符段标注
    if notes:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        for i, note in enumerate(notes):
            color = colors[i % len(colors)]
            ax.axvspan(note["start_time"], note["end_time"],
                       alpha=0.15, color=color, zorder=0)
            mid_x = (note["start_time"] + note["end_time"]) / 2
            ax.annotate(
                note["note"],
                xy=(mid_x, note["avg_freq"]),
                fontsize=8,
                ha="center",
                va="bottom",
                color="#222222",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.7),
            )

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Frequency (Hz)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(time_s[0], time_s[-1])
    ax.set_ylim(50, 1200)
    ax.grid(True, alpha=0.3)

    # 添加颜色条
    cbar = plt.colorbar(ax.collections[0], ax=ax, label="Confidence")
    cbar.set_label("Confidence", fontsize=10)

    # 乐句分割线
    if phrases:
        for p in phrases:
            ax.axvline(x=p["start_time"], color="red", linestyle="--",
                       alpha=0.4, linewidth=1.0, zorder=5)
            mid_x = (p["start_time"] + p["end_time"]) / 2
            label_text = f'#{p["index"]}'
            if p.get("lyric"):
                label_text += f' {p["lyric"]}'
            ax.annotate(
                label_text,
                xy=(mid_x, ax.get_ylim()[1]),
                fontsize=8, ha="center", va="bottom",
                color="#cc0000", fontweight="bold",
                annotation_clip=False,
            )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"图表已保存: {save_path}")

    return fig



def plot_pitch_contour_on_axes(
    fig: "Figure",
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    notes: Optional[list[dict]] = None,
    phrases: Optional[list[dict]] = None,
    title: str = "Pitch Contour",
):
    """在已有的 Figure 上绘制音高轮廓（不创建新 Figure，供 GUI 嵌入用）。"""
    fig.clear()
    ax = fig.add_subplot(111)

    f0_plot = f0_hz.copy()
    f0_plot[f0_plot <= 0] = np.nan

    ax.scatter(time_s, f0_plot, c=confidence, cmap="plasma",
               s=2, alpha=0.7, edgecolors="none", vmin=0.4, vmax=1.0)
    ax.plot(time_s, f0_plot, linewidth=0.6, color="#333333", alpha=0.5)

    if notes:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        for i, note in enumerate(notes):
            color = colors[i % len(colors)]
            ax.axvspan(note["start_time"], note["end_time"],
                       alpha=0.15, color=color, zorder=0)
            mid_x = (note["start_time"] + note["end_time"]) / 2
            ax.annotate(
                note["note"],
                xy=(mid_x, note["avg_freq"]),
                fontsize=7, ha="center", va="bottom",
                color="#222222", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.7),
            )

    # 乐句线
    if phrases:
        for p in phrases:
            ax.axvline(x=p["start_time"], color="red", linestyle="--",
                       alpha=0.4, linewidth=1.0, zorder=5)
            mid_x = (p["start_time"] + p["end_time"]) / 2
            label_text = f'#{p["index"]}'
            if p.get("lyric"):
                label_text += f' {p["lyric"]}'
            ax.annotate(label_text, xy=(mid_x, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1000),
                        fontsize=7, ha="center", va="bottom",
                        color="#cc0000", fontweight="bold", annotation_clip=False)

    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Frequency (Hz)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(time_s[0], time_s[-1])
    ax.set_ylim(50, 1200)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

def plot_midi_pianoroll(
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    notes: Optional[list[dict]] = None,
    phrases: Optional[list[dict]] = None,
    title: str = "MIDI Piano Roll (钢琴卷帘)",
    save_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (16, 6),
    dpi: int = 120,
) -> plt.Figure:
    """
    绘制 MIDI 钢琴卷帘视图。

    Y 轴为 MIDI 音符号，X 轴为时间。
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    from .note_quantizer import freq_to_midi
    midi_continuous = freq_to_midi(f0_hz)
    midi_plot = midi_continuous.copy()
    midi_plot[midi_plot < 0] = np.nan

    ax.scatter(time_s, midi_plot, c=confidence, cmap="plasma",
               s=2, alpha=0.7, edgecolors="none", vmin=0.4, vmax=1.0)
    ax.plot(time_s, midi_plot, linewidth=0.6, color="#333333", alpha=0.5)

    # 钢琴卷帘的横向网格线（半音）
    midi_min = max(0, int(np.nanmin(midi_plot)) - 1)
    midi_max = min(127, int(np.nanmax(midi_plot)) + 1)
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    for midi_val in range(midi_min, midi_max + 1):
        note = note_names[midi_val % 12]
        octave = midi_val // 12 - 1
        label = f"{note}{octave}"
        linestyle = "-" if note == "C" else ":"
        alpha = 0.4 if note == "C" else 0.15
        ax.axhline(y=midi_val, color="gray", linestyle=linestyle, alpha=alpha, linewidth=0.8)
        ax.text(time_s[0], midi_val, label, fontsize=7, va="center", ha="left",
                alpha=0.6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.5))

    # 音符段
    if notes:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        for i, note in enumerate(notes):
            color = colors[i % len(colors)]
            ax.axvspan(note["start_time"], note["end_time"],
                       alpha=0.15, color=color, zorder=0)

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("MIDI Note Number", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(time_s[0], time_s[-1])
    ax.set_ylim(midi_min - 1, midi_max + 1)
    ax.grid(True, alpha=0.2)

    # 乐句分割线
    if phrases:
        for p in phrases:
            ax.axvline(x=p["start_time"], color="red", linestyle="--",
                       alpha=0.4, linewidth=1.0, zorder=5)
            mid_x = (p["start_time"] + p["end_time"]) / 2
            label_text = f'#{p["index"]}'
            if p.get("lyric"):
                label_text += f' {p["lyric"]}'
            ax.annotate(
                label_text,
                xy=(mid_x, ax.get_ylim()[1]),
                fontsize=7, ha="center", va="bottom",
                color="#cc0000", fontweight="bold",
                annotation_clip=False,
            )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"图表已保存: {save_path}")

    return fig


def plot_midi_pianoroll_on_axes(
    fig: "Figure",
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    notes: Optional[list[dict]] = None,
    phrases: Optional[list[dict]] = None,
    title: str = "MIDI Piano Roll",
):
    """在已有的 Figure 上绘制钢琴卷帘（不创建新 Figure，供 GUI 嵌入用）。"""
    from .note_quantizer import freq_to_midi
    fig.clear()
    ax = fig.add_subplot(111)

    midi_continuous = freq_to_midi(f0_hz)
    midi_plot = midi_continuous.copy()
    midi_plot[midi_plot < 0] = np.nan

    ax.scatter(time_s, midi_plot, c=confidence, cmap="plasma",
               s=2, alpha=0.7, edgecolors="none", vmin=0.4, vmax=1.0)
    ax.plot(time_s, midi_plot, linewidth=0.6, color="#333333", alpha=0.5)

    midi_min = max(0, int(np.nanmin(midi_plot)) - 1) if not np.all(np.isnan(midi_plot)) else 40
    midi_max = min(127, int(np.nanmax(midi_plot)) + 1) if not np.all(np.isnan(midi_plot)) else 84
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    for midi_val in range(midi_min, midi_max + 1):
        note = note_names[midi_val % 12]
        octave = midi_val // 12 - 1
        label = f"{note}{octave}"
        linestyle = "-" if note == "C" else ":"
        alpha = 0.4 if note == "C" else 0.15
        ax.axhline(y=midi_val, color="gray", linestyle=linestyle, alpha=alpha, linewidth=0.8)
        ax.text(time_s[0], midi_val, label, fontsize=7, va="center", ha="left",
                alpha=0.6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.5))

    if notes:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        for i, note in enumerate(notes):
            color = colors[i % len(colors)]
            ax.axvspan(note["start_time"], note["end_time"],
                       alpha=0.15, color=color, zorder=0)

    # 乐句线
    if phrases:
        for p in phrases:
            ax.axvline(x=p["start_time"], color="red", linestyle="--",
                       alpha=0.4, linewidth=1.0, zorder=5)
            mid_x = (p["start_time"] + p["end_time"]) / 2
            label_text = f'#{p["index"]}'
            if p.get("lyric"):
                label_text += f' {p["lyric"]}'
            ax.annotate(label_text, xy=(mid_x, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else midi_max),
                        fontsize=7, ha="center", va="bottom",
                        color="#cc0000", fontweight="bold", annotation_clip=False)

    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("MIDI Note Number", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(time_s[0], time_s[-1])
    ax.set_ylim(midi_min - 1, midi_max + 1)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()


def plot_deviation_histogram_on_axes(
    fig: "Figure",
    time_s: np.ndarray,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    title: str = "Pitch Deviation Histogram",
):
    """
    在已有的 Figure 上绘制偏差直方图。
    计算每个有声帧偏离最近标准音高的音分（cents）。
    """
    from .note_quantizer import freq_to_midi, A4_FREQ, A4_MIDI
    fig.clear()
    ax = fig.add_subplot(111)

    voiced = f0_hz > 0
    if voiced.sum() < 10:
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="#888")
        fig.tight_layout()
        return

    f0_v = f0_hz[voiced]
    conf_v = confidence[voiced]
    midi_v = freq_to_midi(f0_v)

    # 每个有声帧偏离最近整数 MIDI 的音分
    cents = (midi_v - np.round(midi_v)) * 100.0

    # 过滤极端值
    valid = np.abs(cents) < 150
    cents = cents[valid]
    conf_valid = conf_v[valid]

    if len(cents) == 0:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="#888")
        fig.tight_layout()
        return

    # 直方图
    bins = np.linspace(-100, 100, 41)  # 5 cent bins
    ax.hist(cents, bins=bins, color="#4a90d9", edgecolor="#2c5f8a",
            alpha=0.85, weights=conf_valid)

    # ±50 音分合格线
    ax.axvline(x=-50, color="#cc4444", linestyle="--", linewidth=1.5, alpha=0.7, label="+/- 50 cents")
    ax.axvline(x=+50, color="#cc4444", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.axvline(x=0, color="#333333", linestyle="-", linewidth=1.0, alpha=0.5, label="Perfect pitch")

    # 统计标注
    within_50 = np.sum(np.abs(cents) <= 50) / len(cents) * 100
    mean_dev = np.mean(np.abs(cents))
    ax.text(0.98, 0.95, f"Within +/-50c: {within_50:.1f}%\nMean |dev|: {mean_dev:.1f} cents",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=11, bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.9))

    ax.set_xlabel("Deviation (cents)", fontsize=11)
    ax.set_ylabel("Frame Count", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(-105, 105)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
