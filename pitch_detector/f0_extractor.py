"""
F0 (基频) 提取模块
算法优先级：parselmouth (Praat) > librosa.pyin > 纯 numpy YIN

parselmouth 是 Praat 语音分析软件的 Python 封装，其自相关 pitch 检测
是语音学界的事实标准，对谐波混淆和八度误差的处理优于 pyin 和 YIN。
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf

import platform
if platform.system() == "Darwin" and "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"


def load_audio(filepath: Union[str, Path], target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """加载音频文件，转为单声道并重采样到目标采样率。"""
    import imageio_ffmpeg

    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    SF_FORMATS = {'.wav', '.flac', '.ogg', '.aiff', '.aif', '.au', '.caf'}

    if suffix in SF_FORMATS:
        audio, sr = sf.read(str(filepath))
    else:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
        subprocess.run(
            [ffmpeg, "-y", "-i", str(filepath),
             "-ac", "1", "-ar", str(target_sr),
             "-sample_fmt", "s16", "-f", "wav", str(tmp_wav)],
            check=True, capture_output=True,
        )
        audio, sr = sf.read(str(tmp_wav))
        tmp_wav.unlink(missing_ok=True)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != target_sr:
        from scipy.signal import resample
        n_samples = int(len(audio) * target_sr / sr)
        audio = resample(audio.astype(np.float64), n_samples)
        sr = target_sr

    return audio.astype(np.float32), sr


def _extract_f0_parselmouth(
    audio: np.ndarray,
    sample_rate: int,
    fmin: float = 80.0,
    fmax: float = 1000.0,
    hop_length: int = 256,
    voicing_threshold: float = 0.45,
    silence_threshold: float = 0.03,
    octave_cost: float = 0.01,
    octave_jump_cost: float = 0.35,
    voiced_unvoiced_cost: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    使用 parselmouth (Praat) 提取 F0。

    Praat 的 "To Pitch (ac)" 自相关检测 + 路径搜索算法天然具备：
      - 静音检测（silence_threshold + voicing_threshold）
      - 八度纠错（octave_cost + octave_jump_cost 全局路径最优）
      - 逐帧强度（strength）作为置信度

    Args:
        voicing_threshold: 发声判定阈值 (0-1)，越低越敏感，默认 0.45
        silence_threshold: 静音判定阈值，默认 0.03
        octave_cost: 八度跳变代价，越大越倾向保持当前八度，默认 0.01
        octave_jump_cost: 八度间跳变代价，默认 0.35
        voiced_unvoiced_cost: 有声/无声切换代价，默认 0.14
    """
    import parselmouth

    time_step = hop_length / sample_rate

    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sample_rate)

    # 使用完整 Praat 命令，传入所有 pitch 参数
    pitch = parselmouth.praat.call(
        snd, "To Pitch (ac)",
        time_step,           # 1. time_step
        fmin,                # 2. pitch_floor
        15,                  # 3. very accurate (15 periods per window)
        "no",                # 4. silence_threshold: "no" = use default
        silence_threshold,   # 5. silence_threshold
        voicing_threshold,   # 6. voicing_threshold
        octave_cost,         # 7. octave_cost
        octave_jump_cost,    # 8. octave_jump_cost
        voiced_unvoiced_cost,# 9. voiced_unvoiced_cost
        fmax,                # 10. pitch_ceiling
    )

    f0 = pitch.selected_array['frequency']  # 0.0 for unvoiced
    strength = pitch.selected_array['strength']  # 0-1

    # Praat 可能返回比预期多一帧或少一帧，对齐到 n_frames
    n_expected = (len(audio) - 2048) // hop_length + 1
    n_actual = len(f0)

    if n_actual < n_expected:
        f0 = np.pad(f0, (0, n_expected - n_actual), constant_values=0.0)
        strength = np.pad(strength, (0, n_expected - n_actual), constant_values=0.0)
    elif n_actual > n_expected:
        f0 = f0[:n_expected]
        strength = strength[:n_expected]

    time_s = np.arange(len(f0)) * time_step

    return time_s, f0.astype(np.float32), strength.astype(np.float32)


def _extract_f0_pyin(
    audio: np.ndarray,
    sample_rate: int,
    fmin: float = 80.0,
    fmax: float = 1000.0,
    hop_length: int = 256,
    frame_length: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用 librosa.pyin 提取 F0（回退方案）。"""
    import librosa

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y=audio.astype(np.float64),
        fmin=fmin, fmax=fmax,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        fill_na=0.0,
    )

    n_frames = len(f0)
    time_s = np.arange(n_frames) * hop_length / sample_rate
    return time_s, f0.astype(np.float32), voiced_prob.astype(np.float32)


def _extract_f0_yin(
    audio: np.ndarray,
    sample_rate: int,
    fmin: float = 80.0,
    fmax: float = 1000.0,
    hop_length: int = 256,
    frame_length: int = 2048,
    threshold: float = 0.05,
    energy_db_margin: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """纯 numpy YIN 实现（最后回退方案）。"""
    import numpy as np

    def _yin_difference(a, tau_max):
        n = len(a)
        d = np.zeros(tau_max)
        for tau in range(tau_max):
            diff = a[:n - tau] - a[tau:]
            d[tau] = np.sum(diff * diff)
        return d

    def _cumulative_mean(d):
        n = len(d)
        d_norm = np.ones(n)
        running_sum = 0.0
        for tau in range(1, n):
            running_sum += d[tau]
            d_norm[tau] = d[tau] * tau / running_sum if running_sum > 0 else 1.0
        return d_norm

    def _rms_db(frame):
        rms = np.sqrt(np.mean(frame * frame))
        return 20.0 * np.log10(rms) if rms > 1e-10 else -120.0

    tau_min = int(sample_rate / fmax)
    tau_max = int(sample_rate / fmin)

    n_frames = (len(audio) - frame_length) // hop_length + 1
    f0 = np.zeros(n_frames)
    confidence = np.zeros(n_frames)
    time_s = np.arange(n_frames) * hop_length / sample_rate

    # 估计噪底
    energies = [_rms_db(audio[i*hop_length:i*hop_length+frame_length]) for i in range(min(n_frames, 500))]
    energies = np.array(energies)
    noise_floor = np.median(np.sort(energies)[:max(1, int(len(energies)*0.1))])
    energy_threshold = noise_floor + energy_db_margin

    for i in range(n_frames):
        start = i * hop_length
        frame = audio[start:start + frame_length]
        if len(frame) < frame_length:
            break

        if _rms_db(frame) < energy_threshold:
            continue

        d = _yin_difference(frame, tau_max)
        d_norm = _cumulative_mean(d)

        below = d_norm[tau_min:] < threshold
        if not below.any():
            continue

        tau = tau_min + int(np.argmax(below))
        if 1 < tau < len(d_norm) - 1:
            a, b, g = d_norm[tau-1], d_norm[tau], d_norm[tau+1]
            denom = a - 2*b + g
            if denom != 0 and abs(denom) > 1e-10:
                tau = tau + (a - g) / (2 * denom)

        f0[i] = sample_rate / tau
        tau_int = int(round(tau))
        confidence[i] = max(0.0, min(1.0, (1.0 - d_norm[tau_int]) * 4.0))

    return time_s, f0, confidence


def extract_f0(
    audio: np.ndarray,
    sample_rate: int,
    hop_length: int = 256,
    fmin: float = 80.0,
    fmax: float = 1000.0,
    model_capacity: str = "full",
    device: Optional = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    提取 F0（基频）。
    优先级：parselmouth (Praat) > librosa.pyin > 纯 numpy YIN

    Returns:
        (time_seconds, frequency_hz, confidence) — confidence ∈ [0, 1]
    """
    # 1) parselmouth (Praat)
    try:
        time_s, f0, confidence = _extract_f0_parselmouth(
            audio, sample_rate,
            fmin=fmin, fmax=fmax,
            hop_length=hop_length,
        )
        print("  使用算法: parselmouth (Praat 自相关)")
        return time_s, f0, confidence
    except Exception as e:
        print(f"  parselmouth 不可用 ({e})")

    # 2) librosa.pyin
    try:
        time_s, f0, confidence = _extract_f0_pyin(
            audio, sample_rate,
            fmin=fmin, fmax=fmax,
            hop_length=hop_length,
        )
        print("  使用算法: librosa.pyin")
        return time_s, f0, confidence
    except Exception as e:
        print(f"  pyin 不可用 ({e})")

    # 3) 纯 numpy YIN
    time_s, f0, confidence = _extract_f0_yin(
        audio, sample_rate,
        fmin=fmin, fmax=fmax,
        hop_length=hop_length,
        threshold=0.05, energy_db_margin=20.0,
    )
    print("  使用算法: 纯 numpy YIN (最终回退)")
    return time_s, f0, confidence


def smooth_f0(
    f0: np.ndarray,
    confidence: np.ndarray,
    conf_threshold: float = 0.6,
    window_size: int = 5,
) -> np.ndarray:
    """对 F0 曲线做平滑处理：低置信度置零 + 中值滤波"""
    f0_smooth = f0.copy()
    f0_smooth[confidence < conf_threshold] = 0.0

    voiced = f0_smooth > 0
    if voiced.sum() >= 3:
        from scipy.ndimage import median_filter
        smoothed = median_filter(f0_smooth, size=window_size)
        f0_smooth[voiced] = smoothed[voiced]

    return f0_smooth
