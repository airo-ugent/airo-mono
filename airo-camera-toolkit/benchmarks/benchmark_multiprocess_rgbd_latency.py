"""Latency benchmark for the multiprocess RGBD camera pipeline.

Measures end-to-end latency from frame capture (publisher side) to
frame availability (receiver side) for FullHD (1920×1080) RGBD images
published at 60 FPS using Zenoh (with shared-memory transport if ``--shm`` is passed).

Frame data size (RGBDFrameBuffer, no point cloud):
  RGB image:    1920 × 1080 × 3 × uint8  =   6.2 MB
  Depth image:  1920 × 1080 × 3 × uint8  =   6.2 MB
  Depth map:    1920 × 1080 × 1 × float32 =   8.3 MB
  Intrinsics:   3 × 3 × float64           =   0.0 MB
  ─────────────────────────────────────────────────
  Total per frame                          ≈  20.7 MB
  At 60 FPS                                ≈ 1.24 GB/s

Latency is measured as:
  latency = time_received − frame_timestamp

where ``frame_timestamp`` is set by the publisher immediately after
``camera.grab_images()`` returns, and ``time_received`` is recorded in
the receiver immediately after ``grab_images()`` returns.

Usage::

    python benchmarks/benchmark_multiprocess_rgbd_latency.py

Optional arguments::

    --duration   How many seconds to run (default: 10)
    --namespace  Namespace of the camera (default: bench_rgbd_<random>, so that runs cannot disturb each other)
    --fps        Target publisher FPS (default: 60 for the mock camera, 30 for the ZED)
    --shm        Use the Zenoh shared memory transport
    --camera     "mock" (default) or "zed", a connected ZED camera at FullHD with the NEURAL_LIGHT depth mode

With a real camera, the publisher takes the timestamp right after ``grab_images()`` and then retrieves
the images, so the latency also contains the time of those ``retrieve_*`` calls.
"""

from __future__ import annotations

import argparse
import multiprocessing
import queue
import time
import uuid

import numpy as np
from airo_camera_toolkit.cameras.multiprocess.frame_data import RGBDFrameBuffer
from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgbd_camera import (
    MultiprocessRGBDPublisher,
    MultiprocessRGBDReceiver,
)
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.interfaces import RGBDCamera
from airo_typing import (
    CameraIntrinsicsMatrixType,
    CameraResolutionType,
    NumpyDepthMapType,
    NumpyFloatImageType,
    NumpyIntImageType,
)

# ---------------------------------------------------------------------------
# FullHD constants
# ---------------------------------------------------------------------------

RESOLUTION = (1920, 1080)  # (width, height)
W, H = RESOLUTION

# Pre-allocate static image data so the mock camera avoids per-frame allocation
_RGB = np.zeros((H, W, 3), dtype=np.uint8)
_DEPTH_MAP = np.ones((H, W), dtype=np.float32) * 1.5
_DEPTH_IMAGE = np.zeros((H, W, 3), dtype=np.uint8)
_INTRINSICS = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Mock camera
# ---------------------------------------------------------------------------


class MockFullHDRGBDCamera(RGBDCamera):
    """Mock FullHD RGBD camera that returns static pre-allocated arrays."""

    def __init__(self, fps: float = 60.0) -> None:
        self._fps = fps
        self._period = 1.0 / fps

    @property
    def resolution(self) -> CameraResolutionType:
        return RESOLUTION

    @property
    def fps(self) -> float:
        return self._fps

    def grab_images(self) -> None:
        time.sleep(self._period)

    def retrieve_rgb_image(self) -> NumpyFloatImageType:
        return _RGB.astype(np.float32) / 255.0

    def retrieve_rgb_image_as_int(self) -> NumpyIntImageType:
        return _RGB

    def intrinsics_matrix(self) -> CameraIntrinsicsMatrixType:
        return _INTRINSICS

    def retrieve_depth_map(self) -> NumpyDepthMapType:
        return _DEPTH_MAP

    def retrieve_depth_image(self) -> NumpyIntImageType:
        return _DEPTH_IMAGE


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def _receiver_worker(
    namespace: str, duration: float, result_queue: multiprocessing.Queue, zenoh_options: ZenohOptions
) -> None:
    """Runs in its own subprocess: connects receiver, collects latency samples."""
    # No timeout: a ZED optimizes its neural depth model for minutes the first time. The parent
    # notices when the publisher dies, so this cannot hang.
    receiver = MultiprocessRGBDReceiver(namespace, enable_pointcloud=False, timeout=None, zenoh_options=zenoh_options)

    latencies_ms = []
    t_start = time.time()

    while time.time() - t_start < duration:
        receiver.grab_images()
        t_received = time.time()
        latency_ms = (t_received - receiver.get_current_timestamp()) * 1000.0
        latencies_ms.append(latency_ms)

    elapsed = time.time() - t_start
    receiver.stop()
    result_queue.put((latencies_ms, elapsed))


def _wait_for_result(
    result_queue: multiprocessing.Queue, publisher: multiprocessing.Process, receiver_proc: multiprocessing.Process
) -> tuple[list[float], float]:
    """Wait for the receiver's result, and fail as soon as the publisher or the receiver has died.

    Raises:
        RuntimeError: If a process ended without a result, for example because the publisher could not start.
    """
    # Drain the queue BEFORE joining the receiver: it cannot exit until its queue feeder thread has
    # flushed the (potentially multi-hundred-kB) result through the pipe, so joining first would deadlock.
    while True:
        try:
            return result_queue.get(timeout=0.5)
        except queue.Empty:
            pass
        for name, process in (("publisher", publisher), ("receiver", receiver_proc)):
            if not process.is_alive():
                try:  # The result may have arrived between the get() and the check.
                    return result_queue.get(timeout=0.5)
                except queue.Empty:
                    raise RuntimeError(
                        f"The {name} process ended with exit code {process.exitcode} before the benchmark finished."
                    ) from None


def run_benchmark(duration: float, namespace: str, fps: float, shm: bool, camera: str = "mock") -> None:
    zenoh_options = ZenohOptions(shm=shm)
    multiprocessing.set_start_method("spawn", force=True)

    frame_size_mb = RGBDFrameBuffer.layout(W, H).nbytes / (1024**2)

    print(f"\n{'─' * 60}")
    print("  Multiprocess RGBD Latency Benchmark")
    print(f"{'─' * 60}")
    print(f"  Camera       : {camera}")
    print(f"  Transport    : {'shared memory' if shm else 'copy'}")
    print(f"  Resolution   : {W} × {H}")
    print(f"  Target FPS   : {fps:.0f}")
    print(f"  Frame size   : {frame_size_mb:.1f} MB")
    print(f"  Bandwidth    : {frame_size_mb * fps / 1024:.2f} GB/s (theoretical)")
    print(f"  Duration     : {duration:.0f} s")
    print(f"{'─' * 60}\n")

    camera_cls: type
    if camera == "zed":
        from airo_camera_toolkit.cameras.zed.zed import Zed

        camera_cls = Zed
        camera_kwargs = {
            "resolution": RESOLUTION,
            "fps": int(fps),
            "depth_mode": Zed.InitParams.NEURAL_LIGHT_DEPTH_MODE,
        }
    else:
        camera_cls = MockFullHDRGBDCamera
        camera_kwargs = {"fps": fps}

    publisher = MultiprocessRGBDPublisher(
        camera_cls=camera_cls,
        camera_kwargs=camera_kwargs,
        namespace=namespace,
        enable_pointcloud=False,
        zenoh_options=zenoh_options,
    )
    publisher.start()

    result_queue: multiprocessing.Queue = multiprocessing.Queue()
    receiver_proc = multiprocessing.Process(
        target=_receiver_worker,
        args=(namespace, duration, result_queue, zenoh_options),
    )
    print("Waiting for receiver to connect...")
    receiver_proc.start()

    try:
        latencies_ms, elapsed = _wait_for_result(result_queue, publisher, receiver_proc)
        receiver_proc.join(timeout=10)
    finally:
        publisher.stop()
        publisher.join(timeout=5)
        for process in (publisher, receiver_proc):
            if process.is_alive():
                process.terminate()

    # ---------------------------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------------------------
    a = np.array(latencies_ms)

    print(f"{'─' * 60}")
    print(f"  Results  ({len(a)} frames over {elapsed:.1f} s)")
    print(f"{'─' * 60}")
    print(f"  Achieved FPS  : {len(a) / elapsed:.1f}")
    print("  Latency (ms):")
    print(f"    mean        : {a.mean():.2f}")
    print(f"    std         : {a.std():.2f}")
    print(f"    min         : {a.min():.2f}")
    print(f"    median (p50): {np.percentile(a, 50):.2f}")
    print(f"    p95         : {np.percentile(a, 95):.2f}")
    print(f"    p99         : {np.percentile(a, 99):.2f}")
    print(f"    max         : {a.max():.2f}")
    print(f"{'─' * 60}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=10.0, help="Benchmark duration in seconds (default: 10)")
    parser.add_argument(
        "--namespace",
        type=str,
        default=None,
        help="Namespace of the camera (default: bench_rgbd_<random>, so that runs cannot disturb each other)",
    )
    parser.add_argument("--fps", type=float, default=None, help="Target publisher FPS (default: 60 mock, 30 ZED)")
    parser.add_argument("--shm", action="store_true", help="Use the Zenoh shared memory transport")
    parser.add_argument("--camera", choices=["mock", "zed"], default="mock", help="Camera to publish (default: mock)")
    args = parser.parse_args()

    default_fps = 30.0 if args.camera == "zed" else 60.0
    run_benchmark(
        duration=args.duration,
        namespace=args.namespace or f"bench_rgbd_{uuid.uuid4().hex[:8]}",
        fps=args.fps or default_fps,
        shm=args.shm,
        camera=args.camera,
    )
