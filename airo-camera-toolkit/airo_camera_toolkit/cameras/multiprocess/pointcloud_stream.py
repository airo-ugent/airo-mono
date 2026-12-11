"""Publishing a camera's point cloud on its own key expression, next to its frames.

The RGBD, stereo RGBD and Zed publishers publish the point cloud as a :class:`PointCloudFrameBuffer`
on ``<namespace>/pointcloud`` rather than inside their frames, so receivers that do not need it
(``enable_pointcloud=False``) never receive those bytes. Receivers that do need it match each point
cloud to its frame by ``frame_id``.
"""

from typing import Any, Callable

import numpy as np
from airo_camera_toolkit.cameras.multiprocess.frame_data import BaseFrameBuffer, FrameLayout, PointCloudFrameBuffer
from airo_camera_toolkit.cameras.multiprocess.side_streams import PublisherSideStream, ReceiverSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import ZenohReader
from airo_typing import CameraResolutionType, PointCloud

POINTCLOUD_NAME = "pointcloud"


def stage_points(
    positions_buf: np.ndarray, colors_buf: np.ndarray, positions: np.ndarray, colors: np.ndarray | None
) -> int:
    """Stage a (possibly sparse) set of points into fixed-size buffers, in place.

    Positions beyond the valid point count are filled with NaN, so a receiver that doesn't check
    the returned count still sees invalid data rather than a previous, larger set's leftovers.
    Missing colors are filled with black.

    Args:
        positions_buf: Pre-allocated ``(N, 3)`` float32 buffer to fill in place.
        colors_buf: Pre-allocated ``(N, 3)`` uint8 buffer to fill in place.
        positions: The ``(M, 3)`` points to stage, with ``M <= N``.
        colors: The ``(M, 3)`` colors of the points, or ``None``.

    Returns:
        The number of valid points written (``M``).
    """
    num_points = positions.shape[0]
    positions_buf[:num_points] = positions
    positions_buf[num_points:] = np.nan
    colors_buf[:num_points] = 0 if colors is None else colors
    return num_points


class PointCloudPublisherStream(PublisherSideStream[PointCloudFrameBuffer]):
    """Publishes the camera's point cloud, which is expensive to retrieve, only while someone receives it."""

    name = POINTCLOUD_NAME

    def setup(self, resolution: CameraResolutionType) -> FrameLayout[PointCloudFrameBuffer]:
        """Allocate the staging buffers, with a slot for every pixel."""
        width, height = resolution
        # Some cameras return sparse point clouds, so there is a buffer slot for every pixel.
        self._positions = np.zeros((width * height, 3), dtype=np.float32)
        self._colors = np.zeros((width * height, 3), dtype=np.uint8)
        return PointCloudFrameBuffer.layout(width, height)

    def capture(self, camera: Any, frame_id: int, frame_timestamp: float) -> PointCloudFrameBuffer:
        """Retrieve the point cloud of the current frame from *camera* into the staging buffers."""
        point_cloud: PointCloud = camera.retrieve_colored_point_cloud()
        num_valid_points = stage_points(self._positions, self._colors, point_cloud.points, point_cloud.colors)
        return PointCloudFrameBuffer(
            **BaseFrameBuffer.header(frame_id, frame_timestamp),
            point_cloud_positions=self._positions,
            point_cloud_colors=self._colors,
            num_valid_points=np.array([num_valid_points], dtype=np.int32),
        )


class PointCloudReceiverStream(ReceiverSideStream[PointCloudFrameBuffer]):
    """Receives the point cloud matching each frame.

    Reading may wait up to the receiver's ``timeout`` for the point cloud that matches the frame, even
    when the receiver does not ``block_until_new_frame``.
    """

    name = POINTCLOUD_NAME
    matches_frames = True

    def layout(self, resolution: CameraResolutionType) -> FrameLayout[PointCloudFrameBuffer]:
        """The wire format of the point clouds of a camera with the given resolution."""
        return PointCloudFrameBuffer.layout(*resolution)

    def sync(
        self,
        reader: ZenohReader[PointCloudFrameBuffer],
        frame_reader: ZenohReader[Any],
        frame: Any,
        frame_count: int,
        wait: Callable[[ZenohReader[Any], int], None],
    ) -> tuple[Any, int, PointCloudFrameBuffer]:
        """Find the point cloud with the same ``frame_id`` as *frame*, moving on to a newer frame if needed.

        Both readers only hold their latest message. A point cloud is published just before its frame,
        so the one matching *frame* has normally arrived already, but it may also still be in flight, or
        already replaced by the next frame's point cloud. In that last case the frame moves on as well.
        """
        point_cloud, point_cloud_count = reader.read()
        while (point_cloud_id := int(point_cloud.frame_id.item())) != (frame_id := int(frame.frame_id.item())):
            if point_cloud_id < frame_id:
                wait(reader, point_cloud_count)
            else:
                # Also when the publisher restarted: its new frame ids start from 0 again.
                wait(frame_reader, frame_count)
                frame, frame_count = frame_reader.read()
            point_cloud, point_cloud_count = reader.read()
        return frame, frame_count, point_cloud


def to_point_cloud(message: PointCloudFrameBuffer) -> PointCloud:
    """The point cloud in *message*, without its invalid points."""
    num_points = message.num_valid_points.item()
    return PointCloud(message.point_cloud_positions[:num_points], message.point_cloud_colors[:num_points])
