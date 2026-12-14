"""Make the soft sound effects in assets/sounds (synthesised, no samples).

    .venv\\Scripts\\python.exe tools\\make_sounds.py

Sounds are off by default in the app; these are short and quiet on purpose.
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RATE = 44100
OUT = ROOT / "assets" / "sounds"


def envelope(n: int, attack: float, release: float) -> np.ndarray:
    t = np.arange(n) / RATE
    env = np.minimum(1.0, t / max(attack, 1e-4))
    tail = np.clip((t[-1] - t) / max(release, 1e-4), 0.0, 1.0)
    return env * tail ** 1.5


def glide(f0: float, f1: float, seconds: float, harmonics: tuple[float, ...] = (1.0, 0.18)) -> np.ndarray:
    n = int(RATE * seconds)
    freq = f0 * (f1 / f0) ** np.linspace(0.0, 1.0, n)  # exponential glide sounds natural
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    return sum(a * np.sin((i + 1) * phase) for i, a in enumerate(harmonics))


def pop() -> np.ndarray:
    s = glide(880, 420, 0.09)
    return s * envelope(len(s), 0.004, 0.08)


def hop() -> np.ndarray:
    s = glide(380, 720, 0.13)
    return s * envelope(len(s), 0.01, 0.1) * 0.8


def land() -> np.ndarray:
    s = glide(170, 80, 0.14, (1.0, 0.3, 0.1))
    rng = np.random.default_rng(7)
    thud = rng.normal(0, 0.25, len(s)) * np.exp(-np.arange(len(s)) / (RATE * 0.015))
    return (s + thud) * envelope(len(s), 0.003, 0.12)


def wake() -> np.ndarray:
    a = glide(660, 660, 0.16, (1.0, 0.25, 0.08))
    b = glide(990, 990, 0.26, (1.0, 0.25, 0.08))
    a *= envelope(len(a), 0.008, 0.15)
    b *= envelope(len(b), 0.008, 0.24)
    out = np.zeros(int(RATE * 0.12) + len(b))
    out[: len(a)] += a
    out[int(RATE * 0.12):] += b
    return out * 0.8


def write(path: Path, samples: np.ndarray, volume: float = 0.22) -> None:
    peak = float(np.max(np.abs(samples))) or 1.0
    pcm = np.round(samples / peak * volume * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("pop", pop), ("hop", hop), ("land", land), ("wake", wake)):
        write(OUT / f"{name}.wav", fn())
        print(f"wrote {OUT / name}.wav")
    return 0


if __name__ == "__main__":
    sys.exit(main())
