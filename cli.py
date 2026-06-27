#!/usr/bin/env python3
"""
命令行入口：音高识别工具
用法: python cli.py <音频文件> [-o 输出目录] [--model tiny|small|medium|large|full]
"""

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).parent))

from pitch_detector.pipeline import PitchPipeline


def main():
    parser = argparse.ArgumentParser(
        description="🎵 音高识别工具 — 从人声提取音高，导出 CSV 和图表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python cli.py vocal.wav                           # 输出到 ./output/
  python cli.py vocal.wav -o ./results --model full  # 最高精度模型
  python cli.py vocal.wav --model tiny                # 轻量快速模型（测试用）
        """,
    )
    parser.add_argument("audio", help="输入音频文件路径 (WAV/MP3/FLAC 等)")
    parser.add_argument("-o", "--output", default="./output", help="输出目录 (默认: ./output)")
    parser.add_argument("--model", default="full",
                        choices=["tiny", "small", "medium", "large", "full"],
                        help="模型容量 (默认: full)")
    parser.add_argument("--fmin", type=float, default=80.0, help="最低检测频率 Hz (默认: 80，人声)")
    parser.add_argument("--fmax", type=float, default=1000.0, help="最高检测频率 Hz (默认: 1000，人声)")
    parser.add_argument("--conf", type=float, default=0.4, help="置信度阈值 (默认: 0.4，parselmouth 推荐)")
    parser.add_argument("--gap", type=float, default=0.5, help="自动断句最短静音间隔秒数 (默认: 0.5)")
    parser.add_argument("--lyrics", default=None, help="歌词时间轴文件 (可选，格式: [MM:SS.ms] 歌词)")
    parser.add_argument("--midi", action="store_true", help="同时导出 MIDI 文件 (.mid)")

    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"❌ 文件不存在: {audio_path}")
        sys.exit(1)

    print(f"🎤 音高识别开始")
    print(f"   输入: {audio_path}")
    print(f"   模型: {args.model}")
    print(f"   输出: {args.output}")
    print()

    pipeline = PitchPipeline(
        model_capacity=args.model,
        fmin=args.fmin,
        fmax=args.fmax,
        conf_threshold=args.conf,
    )
    pipeline.min_silence_gap = args.gap
    if args.lyrics:
        pipeline.lyrics_file = args.lyrics

    pipeline.process(audio_path)
    basename = audio_path.stem
    pipeline.export_all(args.output, basename=basename)
    if args.midi:
        pipeline.export_midi(args.output, basename=basename)

    print("\n✅ 完成！")


if __name__ == "__main__":
    main()
