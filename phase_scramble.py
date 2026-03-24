"""
phase_scramble.py
-----------------
Randomizes the phase of .wav files while preserving the amplitude spectrum.
Optionally preserves the temporal amplitude envelope of the original signal.
Useful for creating scrambled control stimuli in fMRI auditory localizers.

Usage:
    python phase_scramble.py input.wav                        # single file
    python phase_scramble.py *.wav                            # multiple files
    python phase_scramble.py input.wav -o output.wav          # custom output name
    python phase_scramble.py stim_dir/ -o out_dir/            # directory → directory
    python phase_scramble.py input.wav --n_versions 5         # 5 independent scrambles
    python phase_scramble.py input.wav --seed 42              # reproducible scramble
    python phase_scramble.py input.wav --preserve-envelope    # keep temporal envelope
"""

import argparse
import os
import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from scipy.signal import hilbert


# ---------------------------------------------------------------------------
# Core DSP
# ---------------------------------------------------------------------------

def extract_envelope(signal: np.ndarray, smoothing_samples: int = 0) -> np.ndarray:
    """
    Extract the temporal amplitude envelope of a signal using the Hilbert transform.

    Parameters
    ----------
    signal : np.ndarray
        1-D mono signal.
    smoothing_samples : int
        If > 0, the envelope is smoothed with a moving-average of this width.
        Useful for avoiding very sharp envelope transients being reimposed.

    Returns
    -------
    envelope : np.ndarray
        Non-negative envelope, same length as signal.
    """
    analytic = hilbert(signal)
    envelope = np.abs(analytic)

    if smoothing_samples > 1:
        kernel = np.ones(smoothing_samples) / smoothing_samples
        envelope = np.convolve(envelope, kernel, mode="same")

    # Avoid zeros that would cause division issues later
    envelope = np.maximum(envelope, 1e-8)
    return envelope


def phase_scramble(
    signal: np.ndarray,
    rng: np.random.Generator,
    envelope: np.ndarray | None = None,
) -> np.ndarray:
    """
    Phase-scramble a 1-D (mono) signal.

    Steps
    -----
    1. FFT → complex spectrum
    2. Extract magnitude (amplitude spectrum)
    3. Replace phases with uniform random values in [0, 2π)
       – for a real output we must keep the spectrum Hermitian symmetric:
         the phase at frequency k must equal the *negative* of the phase
         at frequency N-k.
    4. IFFT → real time-domain signal, normalised to original RMS.
    5. (Optional) Reimpose the original temporal amplitude envelope.

    Parameters
    ----------
    signal : np.ndarray
        1-D mono signal (float32 or float64).
    rng : np.random.Generator
        NumPy random generator instance.
    envelope : np.ndarray or None
        If provided, the original signal's temporal envelope is reimposed on the
        scrambled output. Must be the same length as `signal`.
    """
    n = len(signal)
    spectrum = np.fft.rfft(signal)           # shape: n//2 + 1  (real FFT)
    magnitude = np.abs(spectrum)

    # Random phases – only need the positive-frequency half (rfft output)
    # DC (index 0) and Nyquist (index n//2 for even n) should stay real,
    # so we set their imaginary parts to zero (phase 0 or π).
    n_freqs = len(spectrum)
    random_phases = rng.uniform(0, 2 * np.pi, size=n_freqs)
    random_phases[0] = 0.0                   # DC component: keep real
    if n % 2 == 0:
        random_phases[-1] = 0.0              # Nyquist: keep real

    scrambled_spectrum = magnitude * np.exp(1j * random_phases)
    scrambled = np.fft.irfft(scrambled_spectrum, n=n)

    if envelope is not None:
        # Reimpose the original temporal envelope:
        #   1. Remove the scrambled signal's own envelope via division.
        #   2. Multiply in the original envelope.
        scram_envelope = extract_envelope(scrambled)
        scrambled = (scrambled / scram_envelope) * envelope

    # Normalise so the RMS level matches the original
    orig_rms = np.sqrt(np.mean(signal ** 2))
    scram_rms = np.sqrt(np.mean(scrambled ** 2))
    if scram_rms > 0:
        scrambled = scrambled * (orig_rms / scram_rms)

    # Hard clip to [-1, 1] as a safety measure
    scrambled = np.clip(scrambled, -1.0, 1.0)
    return scrambled.astype(signal.dtype)


def process_file(
    input_path: Path,
    output_path: Path,
    n_versions: int = 1,
    seed: int | None = None,
    preserve_envelope: bool = False,
    envelope_smoothing_ms: float = 10.0,
) -> None:
    """Read a WAV, phase-scramble it, and write the result."""
    data, samplerate = sf.read(str(input_path), dtype="float32", always_2d=True)
    # data shape: (n_samples, n_channels)

    rng = np.random.default_rng(seed)

    # Pre-compute envelope per channel if requested
    envelopes = None
    if preserve_envelope:
        smoothing_samples = max(1, int(envelope_smoothing_ms * samplerate / 1000))
        envelopes = [
            extract_envelope(data[:, ch], smoothing_samples=smoothing_samples)
            for ch in range(data.shape[1])
        ]

    for version in range(n_versions):
        # Scramble each channel independently
        scrambled_channels = []
        for ch in range(data.shape[1]):
            env = envelopes[ch] if envelopes is not None else None
            scrambled_channels.append(phase_scramble(data[:, ch], rng, envelope=env))
        scrambled = np.stack(scrambled_channels, axis=1)

        # Build output filename
        if n_versions == 1:
            out = output_path
        else:
            stem = output_path.stem
            suffix = output_path.suffix
            out = output_path.with_name(f"{stem}_v{version + 1:02d}{suffix}")

        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), scrambled, samplerate)
        env_str = " [envelope preserved]" if preserve_envelope else ""
        print(f"  ✓  {input_path.name}  →  {out}  (sr={samplerate} Hz, "
              f"ch={data.shape[1]}, samples={data.shape[0]}){env_str}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_io_pairs(
    inputs: list[str],
    output: str | None,
    n_versions: int,
    suffix: str = "_scrambled",
) -> list[tuple[Path, Path]]:
    """Map input paths to output paths."""
    pairs = []

    # Expand directories
    expanded = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            expanded.extend(sorted(p.glob("*.wav")))
        else:
            expanded.append(p)

    if not expanded:
        sys.exit("No .wav files found.")

    # Single file with explicit output name
    if len(expanded) == 1 and output and not Path(output).is_dir():
        pairs.append((expanded[0], Path(output)))
        return pairs

    # Multiple files or output is a directory
    out_dir = Path(output) if output else None

    for src in expanded:
        if out_dir:
            dst = out_dir / (src.stem + suffix + src.suffix)
        else:
            dst = src.parent / (src.stem + suffix + src.suffix)
        pairs.append((src, dst))

    return pairs


def main():
    parser = argparse.ArgumentParser(
        description="Phase-scramble WAV stimuli for fMRI localizers."
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="Input .wav file(s) or directory containing .wav files."
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output file (single input) or output directory (multiple inputs). "
             "Defaults to <input_stem>_scrambled.wav in the same directory."
    )
    parser.add_argument(
        "--n_versions", type=int, default=1,
        help="Number of independent scrambled versions to produce per file (default: 1)."
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility (default: random)."
    )
    parser.add_argument(
        "--suffix", default="_scrambled",
        help="Suffix appended to output filenames when no explicit -o is given "
             "(default: _scrambled)."
    )

    # ---- Envelope options --------------------------------------------------
    env_group = parser.add_argument_group("Envelope options")
    env_group.add_argument(
        "--preserve-envelope", action="store_true", default=False,
        help="Reimpose the original signal's temporal amplitude envelope on the "
             "scrambled output (default: off). Useful when you want spectral "
             "scrambling but need to keep the loudness contour of the stimulus."
    )
    env_group.add_argument(
        "--envelope-smoothing-ms", type=float, default=10.0,
        metavar="MS",
        help="Half-window (ms) for smoothing the envelope before reimposing it. "
             "Larger values give a smoother envelope; 0 disables smoothing "
             "(default: 10 ms). Only used with --preserve-envelope."
    )
    # ------------------------------------------------------------------------

    args = parser.parse_args()

    pairs = build_io_pairs(args.inputs, args.output, args.n_versions, args.suffix)

    env_label = (
        f"envelope preserved (smoothing={args.envelope_smoothing_ms} ms)"
        if args.preserve_envelope else "envelope NOT preserved"
    )
    print(f"\nPhase-scrambling {len(pairs)} file(s) "
          f"× {args.n_versions} version(s)  [seed={args.seed}]  [{env_label}]\n")

    for src, dst in pairs:
        if not src.exists():
            print(f"  ✗  {src}  — file not found, skipping.")
            continue
        process_file(
            src, dst,
            n_versions=args.n_versions,
            seed=args.seed,
            preserve_envelope=args.preserve_envelope,
            envelope_smoothing_ms=args.envelope_smoothing_ms,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
