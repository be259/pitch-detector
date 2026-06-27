#!/usr/bin/env python3
"""
音高识别 GUI — PyQt6 跨平台桌面界面
macOS & Windows 通用
"""

import os
import sys
import platform
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QSpinBox, QDoubleSpinBox,
    QGroupBox, QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QStatusBar, QMessageBox, QSplitter, QTextEdit, QProgressBar,
    QDialog, QDialogButtonBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QFont, QColor

# ============================================================
# 跨平台字体 & 缓存设置（必须在 import matplotlib 之前）
# ============================================================
def setup_platform():
    """设置跨平台环境变量并返回中文字体名。"""
    import matplotlib.font_manager as fm

    # numba 缓存
    if platform.system() == "Darwin" and "NUMBA_CACHE_DIR" not in os.environ:
        os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
    # matplotlib 缓存
    if platform.system() == "Darwin" and "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

    # 字体检测
    if platform.system() == "Darwin":
        candidates = ["PingFang SC", "Arial Unicode MS", "Heiti SC", "STHeiti"]
    else:
        candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]

    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            return c
    return "sans-serif"


CHINESE_FONT_NAME = setup_platform()

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [CHINESE_FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 安装说明
# ============================================================
SETUP_INSTRUCTIONS = """
<h3>📦 安装依赖</h3>

<p>在终端中执行以下命令：</p>

<pre style="background:#2d2d2d;color:#f8f8f2;padding:12px;border-radius:6px;">
pip install PyQt6 matplotlib numpy scipy soundfile
pip install praat-parselmouth librosa imageio-ffmpeg
</pre>

<p><b>macOS 用户</b>如果遇到权限问题：</p>
<pre style="background:#2d2d2d;color:#f8f8f2;padding:12px;border-radius:6px;">
pip install --user PyQt6 matplotlib numpy scipy soundfile
pip install --user praat-parselmouth librosa imageio-ffmpeg
</pre>

<p><b>⚠️ Python 版本要求：</b>最低 3.9，推荐 3.11+（性能更好、依赖更稳定）。</p>
"""


# ============================================================
# 分析线程
# ============================================================
class AnalysisWorker(QThread):
    """后台运行音高分析，不阻塞 UI。"""
    progress = pyqtSignal(str)
    finished_signal = pyqtSignal(object)  # PitchPipeline 实例
    error_signal = pyqtSignal(str)

    def __init__(self, audio_path, lyrics_path, fmin, fmax, conf, gap):
        super().__init__()
        self.audio_path = audio_path
        self.lyrics_path = lyrics_path
        self.fmin = fmin
        self.fmax = fmax
        self.conf = conf
        self.gap = gap

    def run(self):
        try:
            self.progress.emit("加载音频...")
            from pitch_detector.pipeline import PitchPipeline

            pipeline = PitchPipeline(
                model_capacity="full",
                fmin=self.fmin,
                fmax=self.fmax,
                conf_threshold=self.conf,
            )
            pipeline.min_silence_gap = self.gap

            if self.lyrics_path:
                pipeline.lyrics_file = self.lyrics_path

            self.progress.emit("正在分析...")
            pipeline.process(self.audio_path)
            self.finished_signal.emit(pipeline)

        except Exception as e:
            self.error_signal.emit(str(e))


# ============================================================
# 主窗口
# ============================================================
class PitchDetectorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎵 音高识别 Pitch Detector")
        self.setMinimumSize(1200, 750)
        self.setAcceptDrops(True)

        self.pipeline = None
        self.audio_path: Optional[Path] = None
        self.lyrics_path: Optional[Path] = None
        self.worker: Optional[AnalysisWorker] = None

        self._build_ui()
        self._update_state()

    # ---- UI 构建 ----
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左栏
        left = self._build_left_panel()
        splitter.addWidget(left)

        # 右栏
        right = self._build_right_panel()
        splitter.addWidget(right)

        splitter.setSizes([320, 880])
        root.addWidget(splitter)

        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(0)
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.hide()
        self.status_bar.addPermanentWidget(self.progress_bar)

    def _build_left_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(12)

        # 标题
        title = QLabel("🎵 音高识别")
        title.setFont(QFont(CHINESE_FONT_NAME, 18, QFont.Weight.Bold))
        layout.addWidget(title)

        # --- 音频文件 ---
        audio_group = QGroupBox("📁 音频文件（拖拽或点击选择）")
        al = QVBoxLayout(audio_group)
        self.audio_btn = QPushButton("选择音频文件...")
        self.audio_btn.clicked.connect(self._select_audio)
        self.audio_label = QLabel("未选择")
        self.audio_label.setWordWrap(True)
        self.audio_label.setStyleSheet("color:#888;")
        al.addWidget(self.audio_btn)
        al.addWidget(self.audio_label)
        layout.addWidget(audio_group)

        # --- 歌词文件 ---
        lyrics_group = QGroupBox("📝 歌词时间轴（可选）")
        ll = QVBoxLayout(lyrics_group)
        self.lyrics_btn = QPushButton("选择歌词文件...")
        self.lyrics_btn.clicked.connect(self._select_lyrics)
        self.lyrics_label = QLabel("自动断句（未提供歌词）")
        self.lyrics_label.setWordWrap(True)
        self.lyrics_label.setStyleSheet("color:#888;")
        ll.addWidget(self.lyrics_btn)
        ll.addWidget(self.lyrics_label)
        layout.addWidget(lyrics_group)

        # --- 参数 ---
        param_group = QGroupBox("⚙️ 参数")
        pl = QVBoxLayout(param_group)

        # 频率范围
        freq_row = QHBoxLayout()
        freq_row.addWidget(QLabel("频率范围"))
        self.fmin_spin = QDoubleSpinBox()
        self.fmin_spin.setRange(40, 400)
        self.fmin_spin.setValue(80)
        self.fmin_spin.setSuffix(" Hz")
        freq_row.addWidget(self.fmin_spin)
        freq_row.addWidget(QLabel("–"))
        self.fmax_spin = QDoubleSpinBox()
        self.fmax_spin.setRange(200, 2000)
        self.fmax_spin.setValue(1000)
        self.fmax_spin.setSuffix(" Hz")
        freq_row.addWidget(self.fmax_spin)
        pl.addLayout(freq_row)

        # 置信度
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信阈值"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(40)
        self.conf_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.1, 0.9)
        self.conf_spin.setValue(0.4)
        self.conf_spin.setSingleStep(0.05)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_spin.setValue(v / 100))
        self.conf_spin.valueChanged.connect(lambda v: self.conf_slider.setValue(int(v * 100)))
        conf_row.addWidget(self.conf_slider)
        conf_row.addWidget(self.conf_spin)
        pl.addLayout(conf_row)

        # 间隔
        gap_row = QHBoxLayout()
        gap_row.addWidget(QLabel("断句间隔"))
        self.gap_spin = QDoubleSpinBox()
        self.gap_spin.setRange(0.1, 3.0)
        self.gap_spin.setValue(0.5)
        self.gap_spin.setSingleStep(0.1)
        self.gap_spin.setSuffix(" s")
        gap_row.addWidget(self.gap_spin)
        gap_row.addStretch()
        pl.addLayout(gap_row)

        layout.addWidget(param_group)

        # --- 按钮 ---
        self.analyze_btn = QPushButton("▶  开始分析")
        self.analyze_btn.setMinimumHeight(40)
        self.analyze_btn.setStyleSheet(
            "QPushButton { background: #007aff; color: white; border-radius: 6px; font-size: 15px; font-weight: bold; }"
            "QPushButton:hover { background: #0056cc; }"
            "QPushButton:disabled { background: #cccccc; }"
        )
        self.analyze_btn.clicked.connect(self._start_analysis)
        layout.addWidget(self.analyze_btn)

        self.export_btn = QPushButton("📊 导出 CSV")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_csv)
        layout.addWidget(self.export_btn)

        self.midi_btn = QPushButton("🎹 导出 MIDI")
        self.midi_btn.setEnabled(False)
        self.midi_btn.clicked.connect(self._export_midi)
        layout.addWidget(self.midi_btn)

        # 深色主题开关
        self.theme_btn = QPushButton("🌙 深色模式")
        self.theme_btn.setCheckable(True)
        self.theme_btn.clicked.connect(self._toggle_theme)
        layout.addWidget(self.theme_btn)

        # 安装说明
        setup_btn = QPushButton("📦 安装依赖说明")
        setup_btn.setStyleSheet("QPushButton { color: #666; text-decoration: underline; border: none; }")
        setup_btn.clicked.connect(self._show_setup)
        layout.addWidget(setup_btn)

        layout.addStretch()
        return panel

    def _build_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()

        # Tab 1: 表格
        self.table = PitchTable()
        self.tabs.addTab(self.table, "📋 音符列表")

        # Tab 2: 音高轮廓图（交互式）
        self.contour_canvas = InteractiveChart()
        self.tabs.addTab(self.contour_canvas, "📈 音高轮廓")

        # Tab 3: 钢琴卷帘（交互式）
        self.piano_canvas = InteractiveChart()
        self.tabs.addTab(self.piano_canvas, "🎹 钢琴卷帘")

        # Tab 4: 统计摘要
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setStyleSheet("QTextEdit { font-size: 13px; font-family: monospace; }")
        self.tabs.addTab(self.stats_text, "📊 统计摘要")

        # Tab 5: 偏差直方图
        self.deviation_canvas = InteractiveChart()
        self.tabs.addTab(self.deviation_canvas, "🎯 偏差直方图")

        # 空状态遮罩
        self.placeholder = QLabel(
            "选择音频后点击「开始分析」\n\n支持 WAV / MP3 / FLAC / AAC 等格式\n建议使用 UVR5 分离后的纯净人声"
        )
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setStyleSheet("color: #aaa; font-size: 16px;")
        layout.addWidget(self.placeholder)
        self.tabs.hide()

        layout.addWidget(self.tabs)
        return panel

    # ---- 拖放支持 ----
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in {'.wav', '.mp3', '.flac', '.aac', '.m4a', '.ogg', '.aiff', '.aif'}:
                self._set_audio(path)
                break
            elif path.suffix.lower() in {'.txt', '.md', '.lrc'}:
                self._set_lyrics(path)
                break

    # ---- 文件选择 ----
    def _select_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择音频文件", "",
            "音频文件 (*.wav *.mp3 *.flac *.aac *.m4a *.ogg *.aiff);;所有文件 (*.*)"
        )
        if path:
            self._set_audio(Path(path))

    def _select_lyrics(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择歌词时间轴文件", "",
            "文本文件 (*.txt *.md *.lrc);;所有文件 (*.*)"
        )
        if path:
            self._set_lyrics(Path(path))

    def _set_audio(self, path: Path):
        self.audio_path = path
        self.audio_label.setText(f"📁 {path.name}")
        self.audio_label.setStyleSheet("color:#000;")
        self._update_state()

    def _set_lyrics(self, path: Path):
        self.lyrics_path = path
        self.lyrics_label.setText(f"📝 {path.name}")
        self.lyrics_label.setStyleSheet("color:#000;")
        self._update_state()

    def _update_state(self):
        ready = self.audio_path is not None
        self.analyze_btn.setEnabled(ready)
        self.export_btn.setEnabled(self.pipeline is not None)
        self.midi_btn.setEnabled(self.pipeline is not None)

    # ---- 分析 ----
    def _start_analysis(self):
        if not self.audio_path:
            return

        self.analyze_btn.setEnabled(False)
        self.status_label.setText("⏳ 分析中...")
        self.progress_bar.show()

        self.worker = AnalysisWorker(
            audio_path=self.audio_path,
            lyrics_path=self.lyrics_path,
            fmin=self.fmin_spin.value(),
            fmax=self.fmax_spin.value(),
            conf=self.conf_spin.value(),
            gap=self.gap_spin.value(),
        )
        self.worker.progress.connect(lambda msg: self.status_label.setText(f"⏳ {msg}"))
        self.worker.finished_signal.connect(self._on_analysis_done)
        self.worker.error_signal.connect(self._on_analysis_error)
        self.worker.start()

    def _on_analysis_done(self, pipeline):
        self.pipeline = pipeline
        self.progress_bar.hide()
        self.status_label.setText(
            f"✅ 分析完成 — {len(pipeline.notes)} 个音符"
            + (f"，{len(pipeline.phrases)} 个乐句" if pipeline.phrases else "")
        )
        self.analyze_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self._show_results()

    def _on_analysis_error(self, error_msg):
        self.progress_bar.hide()
        self.status_label.setText("❌ 分析失败")
        self.analyze_btn.setEnabled(True)
        QMessageBox.critical(self, "分析错误", f"分析过程中出现错误：\n\n{error_msg}")

    def _show_results(self):
        self.placeholder.hide()
        self.tabs.show()

        total_dur = float(self.pipeline.time_s[-1])
        title = self.audio_path.stem if self.audio_path else "output"

        # 表格
        self.table.load_data(self.pipeline.notes, self.pipeline.phrases)

        # 轮廓图（直接画在 canvas 自带的 figure 上，保持工具栏绑定）
        self.contour_canvas.set_total_duration(total_dur)
        self.contour_canvas.draw_contour(self.pipeline, f"Pitch Contour - {title}")

        # 钢琴卷帘
        self.piano_canvas.set_total_duration(total_dur)
        self.piano_canvas.draw_pianoroll(self.pipeline, f"MIDI Piano Roll - {title}")

        # 统计摘要
        self._show_stats()

        # 偏差直方图
        self.deviation_canvas.set_total_duration(total_dur)
        self.deviation_canvas.draw_deviation(self.pipeline, f"Pitch Deviation - {title}")

    # Drawing methods moved to InteractiveChart class

    def _show_stats(self):
        """显示统计摘要。"""
        s = self.pipeline.stats
        if not s:
            return
        lines = [
            "═══════════════════════════════════",
            "         📊  统计摘要",
            "═══════════════════════════════════",
            "",
            f"  总时长        {s.get('total_duration_s', 0):.0f}s",
            f"  有声占比      {s.get('voiced_ratio', 0):.1f}%",
            f"  音符数        {s.get('total_notes', 0)}",
            f"  乐句数        {s.get('total_phrases', 0)}",
            "",
            "  ── 音域 ──",
            f"  最低音        {s.get('min_note', '-')}  (MIDI {s.get('min_midi', '-')})",
            f"  最高音        {s.get('max_note', '-')}  (MIDI {s.get('max_midi', '-')})",
            f"  半音跨度      {s.get('semitone_span', '-')}",
            f"  中位音        {s.get('avg_note', '-')}  (MIDI {s.get('avg_midi', '-')})",
            "",
            "  ── 音符 ──",
            f"  最常见音      {s.get('most_freq_note', '-')}  ({s.get('most_freq_count', 0)} 帧)",
            f"  最长音        {s.get('longest_note', '-')}  ({s.get('longest_duration_ms', 0):.0f}ms @ {s.get('longest_start', 0):.1f}s)",
            f"  平均时长      {s.get('avg_note_duration_ms', 0):.1f}ms",
            f"  音符密度      {s.get('note_density', 0)}/s",
            "",
            "═══════════════════════════════════",
        ]
        self.stats_text.setPlainText("\n".join(lines))

    # ---- 导出 ----
    def _export_csv(self):
        if not self.pipeline:
            return
        dir_path = QFileDialog.getExistingDirectory(self, "选择导出目录", str(Path.home()))
        if not dir_path:
            return
        basename = self.audio_path.stem if self.audio_path else "pitch_output"
        try:
            self.pipeline.export_all(dir_path, basename=basename)
            QMessageBox.information(self, "导出成功", f"文件已导出到:\n{dir_path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_midi(self):
        """导出 MIDI 文件。"""
        if not self.pipeline:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 MIDI", str(Path.home() / "output.mid"),
            "MIDI 文件 (*.mid)"
        )
        if not path:
            return
        try:
            basename = Path(path).stem
            out_dir = str(Path(path).parent)
            self.pipeline.export_midi(out_dir, basename=basename)
            QMessageBox.information(self, "导出成功", f"MIDI 已保存:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"mido 库是否安装？\n\n{str(e)}")

    def _toggle_theme(self):
        """切换深色/浅色主题。"""
        dark = self.theme_btn.isChecked()
        self.theme_btn.setText("☀️ 浅色模式" if dark else "🌙 深色模式")

        app = QApplication.instance()
        if dark:
            # 深色 palette
            from PyQt6.QtGui import QPalette
            p = QPalette()
            p.setColor(QPalette.ColorRole.Window, QColor(45, 45, 45))
            p.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
            p.setColor(QPalette.ColorRole.Base, QColor(35, 35, 35))
            p.setColor(QPalette.ColorRole.AlternateBase, QColor(50, 50, 50))
            p.setColor(QPalette.ColorRole.ToolTipBase, QColor(60, 60, 60))
            p.setColor(QPalette.ColorRole.ToolTipText, QColor(220, 220, 220))
            p.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
            p.setColor(QPalette.ColorRole.Button, QColor(55, 55, 55))
            p.setColor(QPalette.ColorRole.ButtonText, QColor(220, 220, 220))
            p.setColor(QPalette.ColorRole.BrightText, QColor(255, 100, 100))
            p.setColor(QPalette.ColorRole.Link, QColor(100, 160, 255))
            p.setColor(QPalette.ColorRole.Highlight, QColor(70, 130, 210))
            p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
            app.setPalette(p)
            self.table.table.setStyleSheet(
                "QTableWidget { color: #ddd; background: #2d2d2d; gridline-color: #555; }"
                "QTableWidget::item { padding: 2px 6px; }"
                "QTableWidget::item:selected { color: #fff; background: #4680d0; }"
                "QHeaderView::section { background: #3d3d3d; color: #ddd; }"
            )
            self.stats_text.setStyleSheet(
                "QTextEdit { color: #ddd; background: #2d2d2d; font-size: 13px; font-family: monospace; }"
            )
            plt.style.use("dark_background")
        else:
            app.setPalette(app.style().standardPalette())
            self.table.table.setStyleSheet(
                "QTableWidget { color: #222; background: #fff; gridline-color: #ddd; }"
                "QTableWidget::item { padding: 2px 6px; }"
                "QTableWidget::item:selected { color: #fff; background: #007aff; }"
            )
            self.stats_text.setStyleSheet(
                "QTextEdit { font-size: 13px; font-family: monospace; }"
            )
            plt.style.use("default")

        # 重绘已加载的图表
        if self.pipeline:
            self._show_results()

    # ---- 安装说明 ----
    def _show_setup(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("📦 安装依赖说明")
        dlg.setMinimumWidth(550)
        layout = QVBoxLayout(dlg)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(SETUP_INSTRUCTIONS)
        layout.addWidget(text)
        btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        btn.accepted.connect(dlg.accept)
        layout.addWidget(btn)
        dlg.exec()


# ============================================================
# 表格组件
# ============================================================
class PitchTable(QWidget):
    """音符列表表格，按乐句分组，空行分隔。"""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.table = QTableWidget()
        self.table.setAlternatingRowColors(False)  # 我们自己控制颜色
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setStyleSheet("QTableWidget { color: #222; background: #fff; gridline-color: #ddd; }"
                                 "QTableWidget::item { padding: 2px 6px; }"
                                 "QTableWidget::item:selected { color: #fff; background: #007aff; }")
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

    def load_data(self, notes, phrases):
        headers = ["开始时间", "结束时间", "时长ms", "MIDI", "音名", "频率Hz", "歌词"]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)

        # 给 notes 分配 phrase 索引和歌词
        note_phrase_idx = [-1] * len(notes)
        note_lyric = [""] * len(notes)

        if phrases:
            pi = 0
            for ni, note in enumerate(notes):
                # 找到该 note 所属的 phrase
                while pi < len(phrases) and note["start_time"] >= phrases[pi]["end_time"]:
                    pi += 1
                if pi < len(phrases) and note["start_time"] >= phrases[pi]["start_time"]:
                    note_phrase_idx[ni] = pi
                    note_lyric[ni] = phrases[pi].get("lyric", "")

        # 按乐句分组，计算行数
        rows = []
        prev_phrase = -1
        for ni in range(len(notes)):
            if note_phrase_idx[ni] != prev_phrase and prev_phrase != -1:
                rows.append(None)  # 空行
            rows.append(ni)
            prev_phrase = note_phrase_idx[ni]

        self.table.setRowCount(len(rows))
        colors = [
            QColor("#fff8f0"), QColor("#f8fff8"), QColor("#f0f4ff"),
            QColor("#fff0f8"), QColor("#f8fff0"), QColor("#f0f8ff"),
        ]

        for ri, ni in enumerate(rows):
            if ni is None:
                # 空行
                for ci in range(len(headers)):
                    item = QTableWidgetItem("")
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                    item.setBackground(QColor("#e0e0e0"))
                    item.setForeground(QColor("#e0e0e0"))
                    self.table.setItem(ri, ci, item)
                self.table.setRowHeight(ri, 8)
                continue

            note = notes[ni]
            values = [
                str(note["start_time"]),
                str(note["end_time"]),
                str(note["duration_ms"]),
                str(note["midi"]),
                note["note"],
                str(note["avg_freq"]),
                note_lyric[ni] if ni < len(note_lyric) else "",
            ]

            phrase_idx = note_phrase_idx[ni] if ni < len(note_phrase_idx) else -1
            bg = colors[phrase_idx % len(colors)] if phrase_idx >= 0 else QColor(255, 255, 255)

            for ci, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if phrase_idx >= 0:
                    item.setBackground(bg)
                self.table.setItem(ri, ci, item)
                self.table.setRowHeight(ri, 22)

        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.resizeColumnsToContents()


# ============================================================
# Matplotlib Canvas
# ============================================================
class InteractiveChart(QWidget):
    """交互式图表：matplotlib + 导航工具栏 + 时间跳转。"""

    def __init__(self, total_duration: float = 0):
        super().__init__()
        self.total_duration = total_duration
        self.current_xlim = (0, total_duration or 10)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # 时间跳转栏
        nav_row = QHBoxLayout()
        nav_row.addWidget(QLabel("跳转到"))
        self.time_start = QDoubleSpinBox()
        self.time_start.setRange(0, max(total_duration, 10))
        self.time_start.setDecimals(1)
        self.time_start.setSuffix(" s")
        self.time_start.valueChanged.connect(self._on_time_changed)
        nav_row.addWidget(self.time_start)

        nav_row.addWidget(QLabel("–"))
        self.time_end = QDoubleSpinBox()
        self.time_end.setRange(0, max(total_duration, 10))
        self.time_end.setDecimals(1)
        self.time_end.setSuffix(" s")
        self.time_end.valueChanged.connect(self._on_time_changed)
        nav_row.addWidget(self.time_end)

        self.btn_zoom = QPushButton("应用范围")
        self.btn_zoom.clicked.connect(self._apply_range)
        nav_row.addWidget(self.btn_zoom)

        self.btn_full = QPushButton("显示全部")
        self.btn_full.clicked.connect(self._show_full)
        nav_row.addWidget(self.btn_full)

        self.range_label = QLabel("")
        nav_row.addWidget(self.range_label)
        nav_row.addStretch()
        layout.addLayout(nav_row)

        # Matplotlib figure
        self.fig = Figure(figsize=(12, 4.5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout.addWidget(self.canvas)

        # 导航工具栏（缩放/平移/保存）
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setMaximumHeight(32)
        layout.addWidget(self.toolbar)

    def set_total_duration(self, duration: float):
        self.total_duration = duration
        self.time_start.setRange(0, duration)
        self.time_end.setRange(0, duration)
        if self.time_end.value() < 0.1:
            self.time_end.setValue(duration)

    def _on_time_changed(self):
        start = self.time_start.value()
        end = self.time_end.value()
        if end <= start:
            end = min(start + 1, self.total_duration)
            self.time_end.setValue(end)
        self.range_label.setText(f"({end - start:.1f}s)")

    def _apply_range(self):
        start = self.time_start.value()
        end = self.time_end.value()
        for ax in self.fig.axes:
            ax.set_xlim(start, end)
        self.canvas.draw()

    def _show_full(self):
        for ax in self.fig.axes:
            ax.set_xlim(0, self.total_duration or 10)
        self.time_start.setValue(0)
        self.time_end.setValue(self.total_duration or 10)
        self.canvas.draw()

    def draw_contour(self, pipeline, title: str):
        """在当前 canvas 的 figure 上绘制音高轮廓。"""
        self.fig.clear()
        self.time_start.setValue(0)
        self.time_end.setValue(self.total_duration or 10)
        from pitch_detector.visualizer import plot_pitch_contour_on_axes
        plot_pitch_contour_on_axes(
            self.fig, pipeline.time_s, pipeline.f0_smooth, pipeline.confidence,
            notes=pipeline.notes, phrases=pipeline.phrases, title=title,
        )
        self.canvas.draw()

    def draw_pianoroll(self, pipeline, title: str):
        """在当前 canvas 的 figure 上绘制钢琴卷帘。"""
        self.fig.clear()
        self.time_start.setValue(0)
        self.time_end.setValue(self.total_duration or 10)
        from pitch_detector.visualizer import plot_midi_pianoroll_on_axes
        plot_midi_pianoroll_on_axes(
            self.fig, pipeline.time_s, pipeline.f0_smooth, pipeline.confidence,
            notes=pipeline.notes, phrases=pipeline.phrases, title=title,
        )
        self.canvas.draw()

    def draw_deviation(self, pipeline, title: str):
        """绘制偏差直方图。"""
        self.fig.clear()
        self.time_start.setValue(0)
        from pitch_detector.visualizer import plot_deviation_histogram_on_axes
        plot_deviation_histogram_on_axes(
            self.fig, pipeline.time_s, pipeline.f0_smooth, pipeline.confidence,
            title=title,
        )
        self.canvas.draw()

    def clear(self):
        self.fig.clear()


# ============================================================
# 入口
# ============================================================
def run_gui():
    """启动 GUI 应用。"""
    # macOS 下确保应用名称正确
    if platform.system() == "Darwin":
        try:
            from PyQt6.QtCore import QCoreApplication
            QCoreApplication.setApplicationName("音高识别")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # 全局字体
    font = QFont()
    font.setPointSize(11)
    app.setFont(font)

    window = PitchDetectorGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()
