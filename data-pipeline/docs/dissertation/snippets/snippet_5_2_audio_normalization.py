"""
CODE SNIPPET 5.2 — Audio Normalization & Silence-Handling Logic
Source: sna-data-pipeline/src/normalize_audio.py
"""

import librosa
import numpy as np
import webrtcvad

# ═══════════════════ Pipeline Constants ═══════════════════

TARGET_SR  = 24_000                                 # output sample-rate
VAD_SR     = 16_000                                 # WebRTC VAD requires 16 kHz
FRAME_MS   = 30                                     # analysis window length
FRAME_LEN  = int(TARGET_SR * FRAME_MS / 1000)       # 720 samples @ 24 kHz
VAD_FRAME_LEN = int(VAD_SR * FRAME_MS / 1000)       # 480 samples @ 16 kHz
BUFFER_SEC = 0.4                                    # padding kept around speech edges

MAX_INTERNAL_GAP_MS     = 150                       # gaps longer than this are compressed
TARGET_GAP_MS           = 90                        # compressed gaps clamped to this
MAX_INTERNAL_GAP_FRAMES = int(MAX_INTERNAL_GAP_MS / FRAME_MS)   # 5 frames
TARGET_GAP_FRAMES       = int(TARGET_GAP_MS / FRAME_MS)         # 3 frames

vad = webrtcvad.Vad(2)   # aggressiveness level 2

# ═══════════════════ VAD Mask Smoothing ═══════════════════

def smooth_vad_mask(mask, min_speech_frames=3, bridge_gap_frames=2):
    """Remove spurious noise blips and bridge tiny silence gaps."""
    mask = mask.copy()
    if mask.size == 0:
        return mask

    # Identify contiguous speech runs
    start = None
    runs = []
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))

    # Suppress runs shorter than min_speech_frames (noise blips)
    for rs, re in runs:
        if (re - rs) < min_speech_frames:
            mask[rs:re] = False

    # Bridge silence gaps ≤ bridge_gap_frames between speech regions
    idx = np.where(mask)[0]
    if idx.size == 0:
        return mask
    for i in range(len(idx) - 1):
        gap = idx[i + 1] - idx[i] - 1
        if 0 < gap <= bridge_gap_frames:
            mask[idx[i] + 1 : idx[i + 1]] = True

    return mask

# ═══════════════════ WebRTC VAD Mask Computation ═══════════════════

def compute_vad_mask(audio_24k):
    """Produce a per-frame boolean speech mask for 24 kHz audio."""
    # Down-sample to 16 kHz for WebRTC, convert to 16-bit PCM frames
    audio_vad = librosa.resample(audio_24k, orig_sr=TARGET_SR, target_sr=VAD_SR)
    usable_vad = (len(audio_vad) // VAD_FRAME_LEN) * VAD_FRAME_LEN
    if usable_vad < VAD_FRAME_LEN:
        return np.array([], dtype=bool)

    audio_vad = np.clip(audio_vad[:usable_vad], -1.0, 1.0)
    pcm_vad = (audio_vad * 32767).astype(np.int16).reshape(-1, VAD_FRAME_LEN)
    raw_mask = np.array(
        [vad.is_speech(frame.tobytes(), VAD_SR) for frame in pcm_vad],
        dtype=bool,
    )

    # Smooth then align the 16 kHz mask to the 24 kHz frame grid
    mask = smooth_vad_mask(raw_mask)
    target_frames = len(audio_24k) // FRAME_LEN
    if target_frames == 0:
        return np.array([], dtype=bool)
    if len(mask) > target_frames:
        return mask[:target_frames]
    if len(mask) < target_frames:
        return np.pad(mask, (0, target_frames - len(mask)), constant_values=False)
    return mask

# ═══════════════════ Internal Silence-Gap Compression ═══════════════════

def trim_internal_gaps(audio_24k, speech_mask):
    """Compress long internal silences while preserving natural pacing."""
    n_frames = len(speech_mask)
    chunks = []
    i = 0

    while i < n_frames:
        if speech_mask[i]:
            # Keep contiguous speech frames as-is
            run_start = i
            while i < n_frames and speech_mask[i]:
                i += 1
            chunks.append(audio_24k[run_start * FRAME_LEN : min(i * FRAME_LEN, len(audio_24k))])
        else:
            # Measure silence gap; clamp to 90 ms if it exceeds 150 ms
            gap_start = i
            while i < n_frames and not speech_mask[i]:
                i += 1
            gap_frames = i - gap_start
            keep_frames = TARGET_GAP_FRAMES if gap_frames > MAX_INTERNAL_GAP_FRAMES else gap_frames
            chunks.append(audio_24k[gap_start * FRAME_LEN : min((gap_start + keep_frames) * FRAME_LEN, len(audio_24k))])

    return np.concatenate(chunks) if chunks else audio_24k

# ═══════════════════ SNR-Based Quality Metric Generation ═══════════════════

def compute_metrics(audio_24k, speech_mask):
    """Derive SNR, speech-ratio, and a composite quality score for one clip."""
    n_frames = len(speech_mask)
    usable = n_frames * FRAME_LEN
    audio_24k = audio_24k[:usable]

    frames = audio_24k.reshape(n_frames, FRAME_LEN)
    frame_powers = np.mean(frames.astype(np.float32) ** 2, axis=1)

    speech_powers     = frame_powers[speech_mask]
    non_speech_powers = frame_powers[~speech_mask]

    if speech_powers.size == 0:
        return None

    duration_s   = float(len(audio_24k)) / TARGET_SR
    speech_ratio = float(speech_powers.size / n_frames)

    # Estimate noise floor from the quietest 20 % of non-speech frames
    if non_speech_powers.size >= 4:
        quiet_n = max(1, int(np.ceil(non_speech_powers.size * 0.2)))
        noise_floor = np.mean(np.partition(non_speech_powers, quiet_n - 1)[:quiet_n])
        penalty = 0.0
    else:
        # Fall back to quietest 10 % of all frames when silence is scarce
        quiet_n = max(1, int(np.ceil(n_frames * 0.1)))
        noise_floor = np.mean(np.partition(frame_powers, quiet_n - 1)[:quiet_n])
        penalty = 3.0

    signal_power = np.mean(speech_powers)
    snr_db = float(10.0 * np.log10((signal_power + 1e-10) / (noise_floor + 1e-10)))

    # Penalise clips with very low or suspiciously high speech ratios
    if speech_ratio < 0.35:
        penalty += (0.35 - speech_ratio) * 20.0
    if speech_ratio > 0.95:
        penalty += (speech_ratio - 0.95) * 40.0

    quality_score = float(snr_db - penalty)
    return quality_score, snr_db, speech_ratio, duration_s

# ═══════════════════ Per-Clip Orchestration ═══════════════════

def process_clip(audio_24k):
    """Full per-clip pipeline: VAD trim → gap compress → re-VAD → score."""
    mask = compute_vad_mask(audio_24k)
    if not mask.any():
        return None   # no detectable speech — drop

    # Trim to speech boundaries with 400 ms padding
    speech_idx = np.where(mask)[0]
    frame_sec  = FRAME_MS / 1000.0
    start_sec  = max(0.0, speech_idx[0] * frame_sec - BUFFER_SEC)
    end_sec    = min(len(audio_24k) / TARGET_SR, (speech_idx[-1] + 1) * frame_sec + BUFFER_SEC)
    audio_trimmed = audio_24k[int(start_sec * TARGET_SR) : int(end_sec * TARGET_SR)]

    if len(audio_trimmed) == 0:
        return None

    # Compress internal silence gaps
    start_frame  = int(start_sec / frame_sec)
    end_frame    = min(len(mask), int(end_sec / frame_sec) + 1)
    audio_trimmed = trim_internal_gaps(audio_trimmed, mask[start_frame:end_frame])

    # Re-run VAD on the cleaned result and generate quality metrics
    usable = (len(audio_trimmed) // FRAME_LEN) * FRAME_LEN
    audio_final = np.clip(audio_trimmed[:usable], -1.0, 1.0)
    mask_final  = compute_vad_mask(audio_final)
    metrics     = compute_metrics(audio_final, mask_final)

    if metrics is None:
        return None

    quality_score, snr_db, speech_ratio, duration_s = metrics
    return audio_final, quality_score, snr_db, speech_ratio, duration_s
