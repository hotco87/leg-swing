from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PressureConfig:
    """Parameters used by the manuscript's pressure-processing pipeline."""

    grid_shape: tuple[int, int] = (32, 32)
    low_pressure_threshold: float = 15.0
    hip_rows: int = 14
    speed_window_frames: int = 20
    tilt_window_frames: int = 10
    local_radius: int = 1
    speed_scale: float = 1.2
    lateral_tilt_scale: float = 5.5
    forward_tilt_scale: float = 1.2


def load_pressure_frames(path: str | Path, grid_shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Load pressure frames from CSV, TSV, NPY, or NPZ files.

    Expected output shape is `(frames, rows, cols)`. CSV/TSV files may either
    contain one flattened 32x32 frame per row or a single frame in matrix form.
    """

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        key = "frames" if "frames" in data.files else data.files[0]
        arr = data[key]
    elif suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix == ".tsv" else None
        frame = pd.read_csv(path, sep=sep, header=None, engine="python")
        arr = frame.to_numpy(dtype=float)
    else:
        raise ValueError(f"Unsupported pressure file type: {path.suffix}")

    arr = np.asarray(arr, dtype=float)
    rows, cols = grid_shape
    if arr.ndim == 1:
        arr = arr.reshape(1, rows, cols)
    elif arr.ndim == 2:
        if arr.shape == grid_shape:
            arr = arr.reshape(1, rows, cols)
        elif arr.shape[1] == rows * cols:
            arr = arr.reshape(arr.shape[0], rows, cols)
        else:
            raise ValueError(f"Cannot infer pressure frame shape from {arr.shape}")
    elif arr.ndim == 3:
        if arr.shape[-2:] != grid_shape:
            raise ValueError(f"Expected final dimensions {grid_shape}, got {arr.shape[-2:]}")
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D pressure array, got {arr.ndim}D")
    return arr


def preprocess_pressure_window(frames: np.ndarray, config: PressureConfig) -> np.ndarray:
    """Threshold and normalize a pressure-frame window."""

    frames = np.asarray(frames, dtype=float).copy()
    if frames.ndim != 3:
        raise ValueError("frames must have shape (frames, rows, cols)")
    frames[frames <= config.low_pressure_threshold] = 0.0
    max_value = float(np.nanmax(frames)) if frames.size else 0.0
    if max_value > 0:
        frames = frames / max_value
    return frames


def _weighted_points(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.indices(frame.shape)
    weights = frame.reshape(-1)
    points = np.column_stack([ys.reshape(-1), xs.reshape(-1)])
    keep = weights > 0
    return points[keep].astype(float), weights[keep].astype(float)


def _kmeans_two(points: np.ndarray, weights: np.ndarray, iterations: int = 30) -> np.ndarray:
    if len(points) < 2:
        raise ValueError("At least two nonzero pressure points are required for k=2 clustering")

    order = np.argsort(points[:, 1])
    centers = np.vstack([points[order[0]], points[order[-1]]]).astype(float)
    for _ in range(iterations):
        dist = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        new_centers = centers.copy()
        for k in range(2):
            mask = labels == k
            if mask.any():
                new_centers[k] = np.average(points[mask], axis=0, weights=weights[mask])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return centers[np.argsort(centers[:, 1])]


def _local_sum(frame: np.ndarray, center: np.ndarray, radius: int) -> float:
    row, col = [int(round(v)) for v in center]
    r0 = max(0, row - radius)
    r1 = min(frame.shape[0], row + radius + 1)
    c0 = max(0, col - radius)
    c1 = min(frame.shape[1], col + radius + 1)
    return float(frame[r0:r1, c0:c1].sum())


def estimate_speed(frames: np.ndarray, config: PressureConfig = PressureConfig()) -> dict[str, float]:
    """Estimate normalized locomotion speed from a pressure window.

    The implementation mirrors the manuscript description: hip-contact rows are
    removed, pressure frames are thresholded and normalized, two thigh centers
    are located with k-means, and local pressure amplitudes over time are
    averaged and scaled.
    """

    window = preprocess_pressure_window(frames[: config.speed_window_frames], config)
    if config.hip_rows:
        window[:, -config.hip_rows :, :] = 0.0
    mean_frame = window.mean(axis=0)
    points, weights = _weighted_points(mean_frame)
    centers = _kmeans_two(points, weights)
    traces = []
    for center in centers:
        traces.append([_local_sum(frame, center, config.local_radius) for frame in window])
    amplitudes = [float(np.max(trace) - np.min(trace)) for trace in traces]
    normalized_speed = float(np.mean(amplitudes) * config.speed_scale)
    return {
        "speed": normalized_speed,
        "left_amplitude": amplitudes[0],
        "right_amplitude": amplitudes[1],
        "left_center_row": float(centers[0, 0]),
        "left_center_col": float(centers[0, 1]),
        "right_center_row": float(centers[1, 0]),
        "right_center_col": float(centers[1, 1]),
    }


def estimate_tilt(frames: np.ndarray, config: PressureConfig = PressureConfig()) -> dict[str, float]:
    """Estimate lateral and forward/backward tilt angles from pressure frames."""

    window = preprocess_pressure_window(frames[: config.tilt_window_frames], config)
    avg = window.mean(axis=0)
    rows, cols = avg.shape
    y, x = np.indices((rows, cols))
    z = avg.reshape(-1)
    keep = (z > 0) & (z < 0.95 * max(float(z.max()), 1e-12))
    if keep.sum() < 3:
        raise ValueError("At least three valid pressure points are required for plane fitting")

    design = np.column_stack([x.reshape(-1)[keep], y.reshape(-1)[keep], np.ones(keep.sum())])
    coef, *_ = np.linalg.lstsq(design, z[keep], rcond=None)
    a, b, c = [float(v) for v in coef]
    theta_x = float(np.degrees(np.arctan(a)) * config.lateral_tilt_scale)
    theta_y = float(np.degrees(np.arctan(b)) * config.forward_tilt_scale)
    return {
        "theta_x_deg": theta_x,
        "theta_y_deg": theta_y,
        "plane_a": a,
        "plane_b": b,
        "plane_c": c,
    }


def iter_pressure_files(root: str | Path) -> Iterable[Path]:
    """Yield plausible pressure-data files under a repository/data folder."""

    root = Path(root)
    for suffix in ("*.npy", "*.npz", "*.csv", "*.tsv", "*.txt"):
        yield from root.rglob(suffix)
