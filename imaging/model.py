"""The AI cut-out model: U^2-Net small (u2netp) through onnxruntime on the CPU.

Loading is lazy and thread-safe. A missing or broken model file, or an
onnxruntime that cannot be imported, is logged once and only makes
``available`` False: the cut-out then falls back to colour-based methods.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from storage import paths

log = logging.getLogger(__name__)

MODEL_SIDE = 320
# Pre-processing constants of rembg's u2netp session (ImageNet statistics).
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


def _inference_threads() -> int:
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class Segmenter:
    """Saliency segmentation: which pixels belong to the main subject."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._loaded: bool | None = None  # None until the first load attempt
        self._session: Any = None
        self._input_name = ""
        self._output_name = ""

    def load(self) -> bool:
        """Create the inference session once. Never raises; False when unusable."""
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    self._loaded = self._create_session()
        return self._loaded

    @property
    def available(self) -> bool:
        """True when the model can be used (loads it on first access)."""
        return self.load()

    def _create_session(self) -> bool:
        try:
            import onnxruntime as ort
        except Exception as exc:  # ImportError, or a DLL that fails to load
            log.warning("AI cut-out unavailable: onnxruntime could not be imported (%s)", exc)
            return False
        if not self.model_path.is_file():
            log.warning("AI cut-out unavailable: model not found at %s", self.model_path)
            return False
        try:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.intra_op_num_threads = _inference_threads()
            session = ort.InferenceSession(
                str(self.model_path), options, providers=["CPUExecutionProvider"]
            )
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if not inputs or not outputs:
                raise ValueError("the model has no inputs or outputs")
        except Exception as exc:
            log.warning("AI cut-out unavailable: model could not be loaded (%s)", exc)
            return False
        self._session = session
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        log.info(
            "cut-out model ready (%s, input %s %s, %d threads)",
            self.model_path.name,
            inputs[0].name,
            inputs[0].shape,
            options.intra_op_num_threads,
        )
        return True

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """HxWx3 uint8 picture -> HxW float32 saliency in 0..1 (same size).

        Raises RuntimeError when the model is unavailable or inference fails.
        """
        return self.predict_with_confidence(rgb)[0]

    def predict_with_confidence(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Like ``predict``, plus the model's raw peak score before normalising.

        The peak is close to 1 when the picture has a clear subject and close
        to 0 when it has none (noise, textures, a subject filling the frame);
        the normalised map alone cannot tell those apart.
        """
        if not self.load():
            raise RuntimeError("the cut-out model is not available")
        arr = np.asarray(rgb)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"expected an HxWx3 picture, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        height, width = arr.shape[:2]

        feed = {self._input_name: _preprocess(arr[:, :, :3])}
        try:
            outputs = self._session.run([self._output_name], feed)
        except Exception as exc:
            raise RuntimeError(f"cut-out model inference failed: {exc}") from exc

        pred = np.asarray(outputs[0], dtype=np.float32)[:, 0]
        top, bottom = float(pred.max()), float(pred.min())
        if not (np.isfinite(top) and np.isfinite(bottom)):
            raise RuntimeError("cut-out model returned non-finite values")
        if top - bottom > 1e-12:
            pred = (pred - bottom) / (top - bottom)
        else:
            pred = np.zeros_like(pred)
        return _resize_map(np.squeeze(pred).astype(np.float32), width, height), top


def _preprocess(rgb: np.ndarray) -> np.ndarray:
    """Exactly rembg's u2netp normalisation: 320x320 LANCZOS, /max, mean/std, NCHW."""
    small = Image.fromarray(np.ascontiguousarray(rgb)).resize(
        (MODEL_SIDE, MODEL_SIDE), Image.Resampling.LANCZOS
    )
    x = np.asarray(small)
    x = x / max(float(x.max()), 1e-6)
    x = (x - _MEAN) / _STD
    return x.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def _resize_map(pred: np.ndarray, width: int, height: int) -> np.ndarray:
    if pred.shape == (height, width):
        return np.clip(pred, 0.0, 1.0)
    small = Image.fromarray(np.ascontiguousarray(pred, dtype=np.float32))  # mode "F"
    resized = small.resize((width, height), Image.Resampling.BICUBIC)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


_instance: Segmenter | None = None
_instance_lock = threading.Lock()


def get_segmenter() -> Segmenter:
    """The process-wide segmenter for the bundled model."""
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = Segmenter(paths.model_file())
    return _instance


def _warm_up() -> None:
    try:
        segmenter = get_segmenter()
        if segmenter.load():
            # The first run allocates its buffers; do that before anyone waits.
            segmenter.predict(np.zeros((MODEL_SIDE, MODEL_SIDE, 3), dtype=np.uint8))
    except Exception:
        log.warning("cut-out model warm-up failed", exc_info=True)


def warm_up_async() -> None:
    """Load the model in a background (daemon) thread, e.g. at app start."""
    threading.Thread(target=_warm_up, name="petmaker-model-warm-up", daemon=True).start()
