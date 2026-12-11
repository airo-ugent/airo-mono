"""Helpers shared by the ``__main__`` demos of the multiprocess cameras."""

import time

from loguru import logger


class FpsLogger:
    """Logs the frame rate of a loop, as a warning when it falls below 90% of the camera's frame rate."""

    def __init__(self, camera_fps: float) -> None:
        self._camera_fps = camera_fps
        self._previous: float | None = None

    def tick(self) -> None:
        """Call once per loop iteration."""
        now = time.time()
        if self._previous is not None:
            fps = 1 / (now - self._previous)
            message = f"FPS: {fps:6.2f} / {self._camera_fps:6.2f}"
            if fps < 0.9 * self._camera_fps:
                logger.warning(f"{message} (too slow)")
            else:
                logger.debug(message)
        self._previous = now
