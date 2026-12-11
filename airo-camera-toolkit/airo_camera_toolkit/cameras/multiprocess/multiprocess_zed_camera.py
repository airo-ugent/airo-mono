"""Publisher and receiver classes for multiprocess Zed camera sharing."""

import multiprocessing
from typing import Any, ClassVar

import numpy as np
from airo_camera_toolkit.cameras.multiprocess.demo_utils import shut_down_demo
from airo_camera_toolkit.cameras.multiprocess.frame_data import (
    BaseFrameBuffer,
    FrameLayout,
    SpatialMapBuffer,
    StereoRGBDFrameBuffer,
    ZedFrameBuffer,
)
from airo_camera_toolkit.cameras.multiprocess.multiprocess_stereo_rgbd_camera import (
    MultiprocessStereoRGBDPublisher,
    MultiprocessStereoRGBDReceiver,
)
from airo_camera_toolkit.cameras.multiprocess.pointcloud_stream import stage_points
from airo_camera_toolkit.cameras.multiprocess.side_streams import PublisherSideStream, ReceiverSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import DEFAULT_FIRST_MESSAGE_TIMEOUT
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.cameras.zed.zed import Zed, ZedSpatialMap
from airo_camera_toolkit.interfaces import StereoRGBDCamera
from airo_typing import CameraResolutionType, PointCloud

# Published as the camera pose when positional tracking is disabled, so receivers cannot mistake it for a pose.
_NO_CAMERA_POSE = np.full((4, 4), np.nan)

SPATIAL_MAP_NAME = "spatial_map"


class SpatialMapPublisherStream(PublisherSideStream[SpatialMapBuffer]):
    """Publishes the Zed's spatial map every ``refresh_interval`` frames."""

    name = SPATIAL_MAP_NAME

    def __init__(self, max_chunks: int, max_points: int, refresh_interval: int) -> None:
        self.max_chunks = max_chunks
        self.max_points = max_points
        self.refresh_interval = refresh_interval

    def setup(self, resolution: CameraResolutionType) -> FrameLayout[SpatialMapBuffer]:
        """Allocate the staging buffers for the largest spatial map that fits."""
        self._chunks_updated = np.zeros(self.max_chunks, dtype=np.bool_)
        self._chunk_sizes = np.zeros(self.max_chunks, dtype=np.int32)
        self._point_positions = np.zeros((self.max_points, 3), dtype=np.float32)
        self._point_colors = np.zeros((self.max_points, 3), dtype=np.uint8)
        return SpatialMapBuffer.layout(self.max_chunks, self.max_points)

    def due(self, frame_id: int) -> bool:
        """Whether the spatial map is refreshed at frame *frame_id*."""
        return frame_id % self.refresh_interval == 0

    def capture(self, camera: Any, frame_id: int, frame_timestamp: float) -> SpatialMapBuffer:
        """Update the spatial map of the Zed *camera* and stage it.

        Raises:
            TypeError: If *camera* is not a Zed.
            RuntimeError: If the spatial map does not fit in the preallocated buffers.
        """
        if not isinstance(camera, Zed):
            raise TypeError(f"The spatial map needs a Zed camera, but the camera is a {type(camera).__name__}.")
        camera.request_spatial_map_update()
        spatial_map = camera.retrieve_spatial_map()
        num_chunks = spatial_map.num_chunks

        # For simplicity, just throw an error for now if the map exceeds the preallocated buffers.
        # Could later be improved to only send a partial map.
        if num_chunks > self.max_chunks:
            raise RuntimeError(f"Spatial map has {num_chunks} chunks, exceeding the maximum of {self.max_chunks}.")
        if spatial_map.size > self.max_points:
            raise RuntimeError(
                f"Spatial map has {spatial_map.size} points, exceeding the maximum of {self.max_points}."
            )

        self._chunks_updated[:num_chunks] = spatial_map.chunks_updated
        self._chunk_sizes[:num_chunks] = spatial_map.chunk_sizes
        stage_points(
            self._point_positions,
            self._point_colors,
            spatial_map.full_pointcloud.points,
            spatial_map.full_pointcloud.colors,
        )
        return SpatialMapBuffer(
            **BaseFrameBuffer.header(frame_id, frame_timestamp),
            num_chunks=np.array([num_chunks], dtype=np.int32),
            chunks_updated=self._chunks_updated,
            chunk_sizes=self._chunk_sizes,
            point_positions=self._point_positions,
            point_colors=self._point_colors,
        )


class SpatialMapReceiverStream(ReceiverSideStream[SpatialMapBuffer]):
    """Receives the Zed's spatial map.

    The spatial map is only refreshed every few frames, so it generally belongs to an earlier
    ``frame_id`` than the frame it is read after.
    """

    name = SPATIAL_MAP_NAME

    def __init__(self, max_chunks: int, max_points: int) -> None:
        self.max_chunks = max_chunks
        self.max_points = max_points

    def layout(self, resolution: CameraResolutionType) -> FrameLayout[SpatialMapBuffer]:
        """The wire format of a spatial map of at most ``max_chunks`` chunks and ``max_points`` points."""
        return SpatialMapBuffer.layout(self.max_chunks, self.max_points)

    def spatial_map(self, buf: SpatialMapBuffer) -> ZedSpatialMap:
        """Reconstruct the spatial map from a received message."""
        num_chunks = int(buf.num_chunks.item())
        chunk_sizes = buf.chunk_sizes[:num_chunks]
        # Split the concatenated points at the chunk boundaries. The copies decouple the chunks
        # from the received payload.
        boundaries = np.cumsum(chunk_sizes)[:-1]
        num_points = int(chunk_sizes.sum())
        positions = np.split(buf.point_positions[:num_points].copy(), boundaries)
        colors = np.split(buf.point_colors[:num_points].copy(), boundaries)
        chunks = [
            PointCloud(chunk_positions, chunk_colors) for chunk_positions, chunk_colors in zip(positions, colors)
        ]
        return ZedSpatialMap(chunks, [bool(updated) for updated in buf.chunks_updated[:num_chunks]])


class MultiprocessZedPublisher(MultiprocessStereoRGBDPublisher):
    """Publishes Zed camera data including positional tracking and spatial mapping over Zenoh.

    Publishes the frames of :class:`MultiprocessStereoRGBDPublisher` with the camera pose added,
    and the spatial map (if enabled) on the ``<namespace>/spatial_map`` key expression.
    """

    _frame_type: ClassVar[type[StereoRGBDFrameBuffer]] = ZedFrameBuffer

    def __init__(
        self,
        camera_cls: type,
        camera_kwargs: dict | None = None,
        namespace: str = "camera",
        enable_pointcloud: bool = True,
        max_spatial_map_chunks: int = 10000,
        max_spatial_map_points: int = 1000000,
        map_refresh_interval: int = 5,  # Map is refreshed every N frames
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        camera_kwargs = camera_kwargs or {}
        self.enable_positional_tracking = camera_kwargs.get("camera_tracking_params") is not None
        self.enable_spatial_mapping = camera_kwargs.get("camera_mapping_params") is not None
        spatial_map_streams = (
            [SpatialMapPublisherStream(max_spatial_map_chunks, max_spatial_map_points, map_refresh_interval)]
            if self.enable_spatial_mapping
            else []
        )
        super().__init__(
            camera_cls,
            camera_kwargs,
            namespace,
            enable_pointcloud=enable_pointcloud,
            side_streams=spatial_map_streams,
            zenoh_options=zenoh_options,
        )

    def _capture_fields(self) -> dict[str, np.ndarray]:
        """Capture the camera pose, or NaNs if positional tracking is disabled."""
        pose = self._camera.retrieve_camera_pose() if self.enable_positional_tracking else _NO_CAMERA_POSE
        return {**super()._capture_fields(), "camera_pose": pose}


class MultiprocessZedReceiver(MultiprocessStereoRGBDReceiver):
    """Receives Zed camera data over Zenoh."""

    _frame_type: ClassVar[type[StereoRGBDFrameBuffer]] = ZedFrameBuffer

    def __init__(
        self,
        namespace: str,
        enable_pointcloud: bool = True,
        enable_positional_tracking: bool = False,
        enable_spatial_mapping: bool = False,
        max_spatial_map_chunks: int = 10000,
        max_spatial_map_points: int = 1000000,
        timeout: float | None = DEFAULT_FIRST_MESSAGE_TIMEOUT,
        block_until_new_frame: bool = True,
        zenoh_options: ZenohOptions = ZenohOptions(),
    ) -> None:
        self.enable_positional_tracking = enable_positional_tracking
        self.enable_spatial_mapping = enable_spatial_mapping
        self._spatial_map_stream = SpatialMapReceiverStream(max_spatial_map_chunks, max_spatial_map_points)

        super().__init__(
            namespace,
            enable_pointcloud=enable_pointcloud,
            timeout=timeout,
            block_until_new_frame=block_until_new_frame,
            side_streams=[self._spatial_map_stream] if enable_spatial_mapping else [],
            zenoh_options=zenoh_options,
        )

    def retrieve_camera_pose(self) -> np.ndarray:
        """Returns the 4x4 global pose matrix of the camera if tracking is enabled."""
        if not self.enable_positional_tracking:
            raise RuntimeError("Cannot retrieve camera pose when positional tracking is not enabled.")
        camera_pose = self._last_frame.camera_pose
        if np.isnan(camera_pose).any():
            raise RuntimeError("The publisher has no positional tracking; create it with camera_tracking_params.")
        return camera_pose

    def retrieve_spatial_map(self) -> ZedSpatialMap:
        """Reconstruct the spatial map received with the last grab_images().

        Returns:
            The spatial map, as chunks of points with a flag for each chunk whether it has been updated.
        """
        if not self.enable_spatial_mapping:
            raise RuntimeError("Cannot retrieve spatial map when it is not enabled.")
        return self._spatial_map_stream.spatial_map(self._side_message(self._spatial_map_stream))


if __name__ == "__main__":
    # Example of how to use the MultiprocessZedPublisher and MultiprocessZedReceiver.
    # You can also use the MultiprocessZedReceiver in a different process (e.g. in a different python script).
    import cv2
    import rerun as rr

    def camera_to_rerun(points_cam: np.ndarray) -> np.ndarray:
        """
        Convert points from camera frame (X right, Y down, Z forward)
        to Rerun frame (X right, Y forward, Z up).
        """
        if points_cam.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), but got {points_cam.shape}.")

        points_rerun = np.empty_like(points_cam)

        points_rerun[:, 0] = points_cam[:, 0]  # X -> X
        points_rerun[:, 1] = points_cam[:, 2]  # Z -> Y
        points_rerun[:, 2] = -points_cam[:, 1]  # -Y -> Z

        return points_rerun

    multiprocessing.set_start_method("spawn", force=True)

    resolution = Zed.InitParams.RESOLUTION_720
    camera_fps = 15

    camera_tracking_params = Zed.TrackingParams()
    camera_mapping_params = Zed.MappingParams()
    publisher = MultiprocessZedPublisher(
        Zed,
        camera_kwargs={
            "resolution": resolution,
            "fps": camera_fps,
            "depth_mode": Zed.InitParams.NEURAL_DEPTH_MODE,
            "camera_tracking_params": camera_tracking_params,
            "camera_mapping_params": camera_mapping_params,
        },
    )

    publisher.start()

    receiver = MultiprocessZedReceiver("camera", enable_positional_tracking=True, enable_spatial_mapping=True)
    try:
        receiver.grab_images()

        with np.printoptions(precision=3, suppress=True):
            print("Intrinsics left:\n", receiver.intrinsics_matrix())
            print(
                "Intrinsics right:\n",
                receiver.intrinsics_matrix(view=StereoRGBDCamera.RIGHT_RGB),
            )
            print("Pose right in left:\n", receiver.pose_of_right_view_in_left_view)

        cv2.namedWindow("RGB Image", cv2.WINDOW_NORMAL)
        cv2.namedWindow("RGB Image Right", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Depth Map", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Depth Image", cv2.WINDOW_NORMAL)

        rr.init(f"{MultiprocessZedReceiver.__name__}")
        rr.spawn(memory_limit="2GB")

        # 1. Setup World Coordinate System (Z-Up)
        rr.log("World", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

        rr.log(
            "World/Camera/Pinhole",
            rr.Pinhole(
                resolution=[1280, 720],  # Arbitrary resolution for visualization
                focal_length=700,  # Arbitrary FOV for visualization
            ),
            static=True,
        )

        log_point_cloud = False
        log_spatial_map = True

        while True:
            # Retrieve images and data from the last received frame
            receiver.grab_images()
            image = receiver.retrieve_rgb_image_as_int()
            image_right = receiver.retrieve_rgb_image_as_int(view=StereoRGBDCamera.RIGHT_RGB)
            depth_map = receiver.retrieve_depth_map()
            depth_image = receiver.retrieve_depth_image()
            point_cloud = receiver.retrieve_colored_point_cloud()

            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image_right_bgr = cv2.cvtColor(image_right, cv2.COLOR_RGB2BGR)

            spatial_map = receiver.retrieve_spatial_map()
            pose_matrix = receiver.retrieve_camera_pose()

            # Visualize images using OpenCV
            cv2.imshow("RGB Image", image_bgr)
            cv2.imshow("RGB Image Right", image_right_bgr)
            cv2.imshow("Depth Map", depth_map)
            cv2.imshow("Depth Image", depth_image)

            # If enabled, log point cloud to rerun
            if log_point_cloud:
                # Received arrays are read-only views, so replace NaNs in a copy. Colors are uint8 and cannot be NaN.
                positions = np.nan_to_num(point_cloud.points)
                rr.log(
                    "World/point_cloud",
                    rr.Points3D(
                        positions=camera_to_rerun(positions),
                        colors=point_cloud.colors,
                    ),
                )

            # If enabled, log spatial map to rerun
            if log_spatial_map:
                full_pointcloud = spatial_map.full_pointcloud
                rr.log(
                    "World/spatial_map",
                    rr.Points3D(
                        positions=camera_to_rerun(full_pointcloud.points),
                        colors=full_pointcloud.colors,
                    ),
                )

            # Visualize camera pose in Rerun

            # Extract Translation (first 3 rows, 4th column)
            translation = pose_matrix[:3, 3]

            # Extract Rotation Matrix (3x3 top-left)
            rotation_mat = pose_matrix[:3, :3]

            R_x_90 = np.array(
                [
                    [1, 0, 0],
                    [0, 0, 1],
                    [0, -1, 0],
                ],
                dtype=float,
            )

            rotation_mat = rotation_mat @ R_x_90

            # Log the transform.
            # This moves "World/Camera" (and its child "Pinhole") to the new location.
            rr.log("World/Camera", rr.Transform3D(translation=translation, mat3x3=rotation_mat))

            key = cv2.waitKey(10)
            if key == ord("q"):
                break
            elif key == ord("l"):
                log_point_cloud = not log_point_cloud
    finally:
        shut_down_demo(receiver, publisher)
