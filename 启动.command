#!/bin/bash
# ===================================
# 音高识别软件 — macOS 启动
# 双击运行  |  需要 Python 3.12
# ===================================
cd "$(dirname "$0")"

echo "🎵 Pitch Detector (Python 3.12)"
echo "================================"

# ---------- 找 Python 3.12 ----------
if command -v python3.12 &>/dev/null; then
    PYTHON=python3.12
elif command -v python3 &>/dev/null && python3 --version 2>&1 | grep -q "3.12"; then
    PYTHON=python3
elif command -v python &>/dev/null && python --version 2>&1 | grep -q "3.12"; then
    PYTHON=python
else
    echo ""
    echo "❌ 未找到 Python 3.12"
    echo "请安装 Python 3.12:"
    echo "  https://www.python.org/downloads/release/python-31212/"
    echo ""
    read -p "按回车键退出..."
    exit 1
fi

echo "Python: $($PYTHON --version)"

# ---------- 虚拟环境 ----------
if [ ! -f ".venv_deps_ok" ]; then
    echo ""
    echo "🔧 首次运行，安装依赖（仅需一次）..."
    $PYTHON -m venv .venv 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "⚠️  无法创建虚拟环境，直接安装..."
        $PYTHON -m pip install --user -r requirements.txt 2>&1
    else
        source .venv/bin/activate
        echo "📦 pip install..."
        pip install -r requirements.txt 2>&1
        if [ $? -eq 0 ]; then
            touch .venv_deps_ok
            echo "✅ 环境就绪！"
        else
            echo "⚠️  安装出错，尝试继续..."
        fi
    fi
else
    source .venv/bin/activate 2>/dev/null
fi

# ---------- 启动 ----------
echo ""
echo "🚀 启动 GUI ..."
$PYTHON main.py 2>&1

if [ $? -ne 0 ]; then
    echo ""
    echo "⚠️  异常退出。重试：删除 .venv_deps_ok 后重新双击"
    read -p "按回车键退出..."
fi
