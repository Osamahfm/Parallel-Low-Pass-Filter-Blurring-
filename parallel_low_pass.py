"""Serial and process-parallel Gaussian low-pass filtering for images."""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Sequence

import cv2
import numpy as np


def _validate(
    image: np.ndarray,
    kernel_size: int,
    sigma: float,
    workers: int | None = None,
) -> None:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be a 2D grayscale or 3D color NumPy array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be non-zero")
    if not isinstance(kernel_size, int) or isinstance(kernel_size, bool):
        raise ValueError("kernel_size must be a positive odd integer")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a finite non-negative number")
    if workers is not None and (
        not isinstance(workers, int) or isinstance(workers, bool) or workers < 1
    ):
        raise ValueError("workers must be a positive integer")


def sequential_blur(
    image: np.ndarray, kernel_size: int = 21, sigma: float = 5.0
) -> np.ndarray:
    """Apply Gaussian blur with OpenCV's default border behavior."""
    _validate(image, kernel_size, sigma)
    return cv2.GaussianBlur(
        image, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma
    )


def _blur_chunk(
    chunk: np.ndarray,
    crop_start: int,
    row_count: int,
    kernel_size: int,
    sigma: float,
) -> np.ndarray:
    blurred = cv2.GaussianBlur(
        chunk, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma
    )
    return blurred[crop_start : crop_start + row_count]


def parallel_blur(
    image: np.ndarray,
    workers: int | None = None,
    kernel_size: int = 21,
    sigma: float = 5.0,
) -> np.ndarray:
    """Blur row partitions in processes, including kernel-sized halo rows."""
    _validate(image, kernel_size, sigma, workers)
    worker_count = min(workers or (os.cpu_count() or 1), image.shape[0])
    if worker_count == 1:
        return sequential_blur(image, kernel_size, sigma)

    height = image.shape[0]
    radius = kernel_size // 2
    boundaries = np.linspace(0, height, worker_count + 1, dtype=int)
    chunks = []
    for index in range(worker_count):
        start = int(boundaries[index])
        end = int(boundaries[index + 1])
        extended_start = max(0, start - radius)
        extended_end = min(height, end + radius)
        chunk = image[extended_start:extended_end]
        chunks.append(
            (
                chunk,
                start - extended_start,
                end - start,
                kernel_size,
                sigma,
            )
        )

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        blurred_chunks = list(executor.map(_blur_chunk, *zip(*chunks)))
    return np.concatenate(blurred_chunks, axis=0)


def benchmark(
    image: np.ndarray,
    worker_counts: Sequence[int] | None = None,
    repeats: int = 7,
    kernel_size: int = 21,
    sigma: float = 5.0,
) -> list[dict[str, float | int]]:
    """Return median serial/parallel timings and speedup for each worker count."""
    _validate(image, kernel_size, sigma)
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if worker_counts is None:
        available_cpus = os.cpu_count() or 1
        worker_counts = tuple(
            count
            for count in (1, 2, 4)
            if count <= available_cpus and count <= image.shape[0]
        )
    if not worker_counts:
        raise ValueError("worker_counts must contain at least one worker count")
    for count in worker_counts:
        _validate(image, kernel_size, sigma, count)

    sequential_blur(image, kernel_size, sigma)
    serial_times = []
    for _ in range(repeats):
        started = time.perf_counter()
        sequential_blur(image, kernel_size, sigma)
        serial_times.append(time.perf_counter() - started)
    serial_median = median(serial_times)

    results = []
    for requested_workers in worker_counts:
        actual_workers = min(requested_workers, image.shape[0])
        parallel_blur(image, actual_workers, kernel_size, sigma)
        parallel_times = []
        for _ in range(repeats):
            started = time.perf_counter()
            parallel_blur(image, actual_workers, kernel_size, sigma)
            parallel_times.append(time.perf_counter() - started)
        parallel_median = median(parallel_times)
        speedup = serial_median / parallel_median
        results.append(
            {
                "workers": actual_workers,
                "serial_seconds": serial_median,
                "parallel_seconds": parallel_median,
                "speedup": speedup,
                "efficiency_percent": speedup / actual_workers * 100,
            }
        )
    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a serial or process-parallel Gaussian blur."
    )
    parser.add_argument("input", type=Path, help="input image path")
    parser.add_argument("output", type=Path, help="output image path")
    parser.add_argument("--kernel-size", type=int, default=21)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="process count for parallel mode",
    )
    parser.add_argument(
        "--serial", action="store_true", help="use the serial implementation"
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        metavar="REPEATS",
        help="benchmark available counts among 1, 2, and 4 workers",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    image = cv2.imread(str(args.input), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError("Could not read input image: {}".format(args.input))

    if args.benchmark is not None:
        results = benchmark(
            image,
            repeats=args.benchmark,
            kernel_size=args.kernel_size,
            sigma=args.sigma,
        )
        for result in results:
            print(
                "Workers: {workers} | serial: {serial_seconds:.6f}s | "
                "parallel: {parallel_seconds:.6f}s | speedup: {speedup:.3f}x | "
                "efficiency: {efficiency_percent:.2f}%".format(**result)
            )

    if args.serial:
        output = sequential_blur(image, args.kernel_size, args.sigma)
    else:
        output = parallel_blur(
            image, args.workers, args.kernel_size, args.sigma
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), output):
        raise OSError("Could not write output image: {}".format(args.output))
    print("Saved blurred image to {}".format(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
