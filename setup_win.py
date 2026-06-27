"""
Windows 一键配置 + 启动脚本
被 启动.bat 调用，负责：创建 venv → 安装依赖 → 启动 GUI
"""
import subprocess
import sys
import venv
from pathlib import Path

APP_DIR = Path(__file__).parent
VENV_DIR = APP_DIR / ".venv"
MARKER = APP_DIR / ".venv_deps_ok"
REQS = APP_DIR / "requirements.txt"


def run(cmd, **kwargs):
    """运行命令，失败则抛异常。"""
    result = subprocess.run(cmd, cwd=str(APP_DIR), capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit(result.returncode)
    return result.stdout


def main():
    print("Python:", sys.version)
    print("App dir:", APP_DIR)

    if MARKER.exists():
        print("[OK] Environment already set up, launching...")
    else:
        print("[SETUP] Creating virtual environment...")
        venv.create(VENV_DIR, with_pip=True)

        pip = str(VENV_DIR / "Scripts" / "python.exe")
        print("[SETUP] Installing dependencies (may take a few minutes)...")
        run([pip, "-m", "pip", "install", "-r", str(REQS)])
        MARKER.touch()
        print("[OK] Dependencies installed!")

    # Launch GUI
    print("[RUN] Starting GUI...")
    python_exe = str(VENV_DIR / "Scripts" / "python.exe")
    run([python_exe, str(APP_DIR / "main.py")])


if __name__ == "__main__":
    main()
