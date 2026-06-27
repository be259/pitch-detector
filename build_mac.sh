#!/bin/bash
# macOS 打包脚本：使用 PyInstaller 生成 .app
set -e

cd "$(dirname "$0")"

echo "🔧 安装依赖..."
pip3 install -r requirements.txt

echo "📦 开始打包..."
pyinstaller \
    --name "音高识别" \
    --windowed \
    --add-data "pitch_detector:pitch_detector" \
    --hidden-import torchcrepe \
    --hidden-import librosa \
    --hidden-import scipy.ndimage \
    --hidden-import scipy.signal \
    --hidden-import matplotlib.backends.backend_qt5agg \
    --hidden-import soundfile \
    --hidden-import pydub \
    --collect-all torchcrepe \
    --collect-all matplotlib \
    --noconfirm \
    --clean \
    main.py

echo ""
echo "✅ 打包完成！"
echo "   App 位置: dist/音高识别.app"
echo "   运行: open dist/音高识别.app"
