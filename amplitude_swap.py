"""
amplitude_swap.py
-----------------
Implements the identity-swap amplitude manipulation for fMRI localizers,
for a single category of stimuli.

  IDENTITY SWAP
    The amplitude spectrum of each sound is replaced by the amplitude from a
    *different exemplar* (each exemplar's amplitude is used only once per run —
    derangement shuffle, so no sound ever gets its own amplitude back).
    The phase spectrum of each sound is preserved throughout.

  LPC CONTROL (RMS + spectral flatness)
    After swapping, each output is RMS-normalised back to the original
    loudness. RMS and spectral flatness (Wiener entropy) are printed for
    every file so you can verify the conditions are matched.

Directory layout expected
-------------------------
  stimuli/   *.wav   (all files directly in one folder)

Usage
-----
  python amplitude_swap.py stimuli/ -o output/

  # Reproducible run
  python amplitude_swap.py stimuli/ -o output/ --seed 42
"""

import argparse
import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Core DSP helpers
# ---------------------------------------------------------------------------

def to_mono_float32(data: np.ndarray) -> np.ndarray:
    """Convert to mono float32 in [-1, 1]."""
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data.astype(np.float32)


def pad_or_trim(a: np.ndarray, length: int) -> np.ndarray:
    """Pad with zeros or trim to `length` samples."""
    if len(a) >= length:
        return a[:length]
    return np.concatenate([a, np.zeros(length - len(a), dtype=a.dtype)])


def swap_amplitude(
    phase_signal: np.ndarray,
    amplitude_signal: np.ndarray,
) -> np.ndarray:
    """
    Build a new signal using:
      - the PHASE spectrum of `phase_signal`
      - the MAGNITUDE spectrum of `amplitude_signal`

    Both signals are zero-padded / trimmed to the same length first.
    The output is RMS-normalised to the level of `phase_signal`.
    """
    n = len(phase_signal)
    amp_sig = pad_or_trim(amplitude_signal, n)

    P = np.fft.rfft(phase_signal)
    A = np.fft.rfft(amp_sig)

    combined = np.abs(A) * np.exp(1j * np.angle(P))
    result = np.fft.irfft(combined, n=n).astype(np.float32)

    # RMS-match to the original
    orig_rms   = _rms(phase_signal)
    result_rms = _rms(result)
    if result_rms > 1e-8:
        result = result * (orig_rms / result_rms)

    return np.clip(result, -1.0, 1.0)


# ---------------------------------------------------------------------------
# LPC control metrics
# ---------------------------------------------------------------------------

def _rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def _spectral_flatness(signal: np.ndarray, eps: float = 1e-10) -> float:
    """
    Wiener entropy / spectral flatness in [0, 1].
    1 = white noise, 0 = pure tone / silence.
    """
    mag = np.abs(np.fft.rfft(signal))
    mag = mag[mag > eps]
    if len(mag) == 0:
        return 0.0
    return float(np.exp(np.mean(np.log(mag))) / (np.mean(mag) + eps))


def lpc_report(original: np.ndarray, result: np.ndarray) -> dict:
    """RMS and spectral flatness before/after swap."""
    return {
        "orig_rms":        _rms(original),
        "result_rms":      _rms(result),
        "orig_flatness":   _spectral_flatness(original),
        "result_flatness": _spectral_flatness(result),
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_stimuli(stimuli_dir: Path) -> List[Tuple[Path, np.ndarray, int]]:
    """Load all .wav files directly inside `stimuli_dir`."""
    wavs = sorted(stimuli_dir.glob("*.wav"))
    if not wavs:
        sys.exit(f"No .wav files found in {stimuli_dir}")
    items = []
    for p in wavs:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        signal = to_mono_float32(data)
        items.append((p, signal, sr))
        print(f"  Loaded: {p.name}  ({len(signal)} samples, {sr} Hz)")
    return items


# ---------------------------------------------------------------------------
# Derangement helper
# ---------------------------------------------------------------------------

def _derangement(n: int, rng: np.random.Generator) -> List[int]:
    """
    Return a permutation of 0..n-1 with no fixed points.
    Uses repeated shuffle; falls back to a cyclic shift if needed.
    """
    indices = list(range(n))
    for _ in range(1000):
        shuffled = indices.copy()
        rng.shuffle(shuffled)  # type: ignore[arg-type]
        if all(shuffled[i] != i for i in range(n)):
            return shuffled
    # Guaranteed fallback: rotate by 1
    return indices[1:] + [indices[0]]


# ---------------------------------------------------------------------------
# Identity swap
# ---------------------------------------------------------------------------

def identity_swap(
    items: List[Tuple[Path, np.ndarray, int]],
    output_dir: Path,
    rng: np.random.Generator,
) -> None:
    """
    For each sound, replace its amplitude with that of a different exemplar.
    Each exemplar's amplitude is used exactly once (derangement).
    """
    if len(items) < 2:
        sys.exit("Need at least 2 .wav files to perform an identity swap.")

    output_dir.mkdir(parents=True, exist_ok=True)

    paths   = [p   for p, _, _  in items]
    signals = [sig for _, sig, _ in items]
    srs     = [sr  for _, _, sr  in items]

    donor_idx = _derangement(len(items), rng)

    print(f"\n[Identity Swap]  {len(items)} files\n")

    for i, (path, signal, sr) in enumerate(zip(paths, signals, srs)):
        donor_signal = signals[donor_idx[i]]
        donor_name   = paths[donor_idx[i]].name

        result = swap_amplitude(signal, donor_signal)
        stats  = lpc_report(signal, result)

        out_path = output_dir / path.name
        sf.write(str(out_path), result, sr)

        print(f"  {path.name}  <- amplitude from '{donor_name}'")
        print(f"    RMS       {stats['orig_rms']:.4f} -> {stats['result_rms']:.4f}")
        print(f"    Flatness  {stats['orig_flatness']:.4f} -> {stats['result_flatness']:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Identity-swap amplitude spectra across .wav exemplars for fMRI localizers."
    )
    parser.add_argument(
        "stimuli_dir",
        help="Directory containing .wav files."
    )
    parser.add_argument(
        "-o", "--output", default="output",
        help="Output directory (default: ./output)."
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility."
    )
    args = parser.parse_args()

    stimuli_dir = Path(args.stimuli_dir)
    output_dir  = Path(args.output)
    rng         = np.random.default_rng(args.seed)

    if not stimuli_dir.exists():
        sys.exit(f"Directory not found: {stimuli_dir}")

    print(f"\nLoading stimuli from: {stimuli_dir}")
    items = load_stimuli(stimuli_dir)

    identity_swap(items, output_dir, rng)

    print(f"\nDone. Results written to: {output_dir}/")


if __name__ == "__main__":
    main()
