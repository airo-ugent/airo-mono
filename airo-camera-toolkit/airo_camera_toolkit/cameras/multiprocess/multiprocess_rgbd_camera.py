"""Publisher and receiver classes for multiprocess RGBD camera sharing."""

import multiprocessing
from typing import Any, ClassVar, Sequence

import numpy as np
from airo_camera_toolkit.cameras.multiprocess.demo_utils import FpsLogger
from airo_camera_toolkit.cameras.multiprocess.frame_data import RGBDFrameBuffer
from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgb_camera import (
    MultiprocessRGBPublisher,
    MultiprocessRGBReceiver,
)
from airo_camera_toolkit.cameras.multiprocess.pointcloud_stream import (
    PointCloudPublisherStream,
    PointCloudReceiverStream,
)
from airo_camera_toolkit.cameras.multiprocess.side_streams import PublisherSideStream, ReceiverSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import DEFAULT_FIRST_MESSAGE_TIMEOUT
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.interfaces import RGBDCamera
from airo_camera_toolkit.utils.image_converter import ImageConverter
from airo_typing import NumpyDepthMapType, NumpyIntImageType, PointCloud


class MultiprocessRGBDPublisher(MultiprocessRGBPublisher):
    """Publishes RGBD camera data over Zenoh, and the point cloud on its own key expression if enabled."""

    _frame_type: ClassVar[type[RGBDFrameBuffer]] = RGBDFrameBuffer

    def __init__(
        self,
        camera_cls: type,
        camera_kwargs: dict = {},
        shared_memory_namespace: str = "camera",
        enable_pointcloud: bool = True,
        side_streams: Sequence[PublisherSideStream[Any]] = (),
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        self.enable_pointcloud = enable_pointcloud
        streams = [*([PointCloudPublisherStream()] if enable_pointcloud else []), *side_streams]
        super().__init__(
            camera_cls, camera_kwargs, shared_memory_namespace, side_streams=streams, zenoh_options=zenoh_options
        )

    def _capture_fields(self) -> dict[str, np.ndarray]:
        """Capture the RGB-D data."""
        return {
            **super()._capture_fields(),
            "depth": self._camera.retrieve_depth_map(),
            "depth_image": self._camera.retrieve_depth_image(),
        }


class MultiprocessRGBDReceiver(MultiprocessRGBReceiver, RGBDCamera):
    """Receives RGBD camera data over Zenoh, and the matching point clouds if enabled."""

    _frame_type: ClassVar[type[RGBDFrameBuffer]] = RGBDFrameBuffer

    def __init__(
        self,
        shared_memory_namespace: str,
        enable_pointcloud: bool = True,
        timeout: float | None = DEFAULT_FIRST_MESSAGE_TIMEOUT,
        block_until_new_frame: bool = True,
        side_streams: Sequence[ReceiverSideStream[Any]] = (),
        zenoh_options: ZenohOptions = ZenohOptions(),
    ) -> None:
        self.enable_pointcloud = enable_pointcloud
        self._pointcloud_stream = PointCloudReceiverStream()
        streams = [*([self._pointcloud_stream] if enable_pointcloud else []), *side_streams]
        super().__init__(
            shared_memory_namespace,
            block_until_new_frame=block_until_new_frame,
            timeout=timeout,
            side_streams=streams,
            zenoh_options=zenoh_options,
        )

    def retrieve_depth_map(self) -> NumpyDepthMapType:
        return self._last_frame.depth

    def retrieve_depth_image(self) -> NumpyIntImageType:
        return self._last_frame.depth_image

    def retrieve_colored_point_cloud(self) -> PointCloud:
        if not self.enable_pointcloud:
            raise RuntimeError("Cannot retrieve point cloud when point cloud is not enabled.")
        return self._pointcloud_stream.point_cloud()


if __name__ == "__main__":
    """example of how to use the MultiprocessRGBDPublisher and MultiprocessRGBDReceiver.
    You can also use the MultiprocessRGBDReceiver in a different process (e.g. in a different python script)
    """
    camera_fps = 15

    import cv2
    from airo_camera_toolkit.cameras.zed.zed import Zed

    multiprocessing.set_start_method("spawn", force=True)

    publisher = MultiprocessRGBDPublisher(
        Zed,
        camera_kwargs={
            "resolution": Zed.InitParams.RESOLUTION_1080,
            "fps": camera_fps,
            "depth_mode": Zed.InitParams.NEURAL_DEPTH_MODE,
        },
    )

    publisher.start()
    receiver = MultiprocessRGBDReceiver("camera")
    try:
        cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
        cv2.namedWindow("DEPTH", cv2.WINDOW_NORMAL)

        fps_logger = FpsLogger(camera_fps)

        while True:
            fps_logger.tick()

            receiver.grab_images()
            pcd = receiver.retrieve_colored_point_cloud()
            depth_image = receiver.retrieve_depth_map()

            image_rgb = receiver.retrieve_rgb_image_as_int()
            image = ImageConverter.from_numpy_int_format(image_rgb).image_in_opencv_format
            cv2.imshow("RGB", image)
            cv2.imshow("DEPTH", depth_image)
            key = cv2.waitKey(10)
            if key == ord("q"):
                break
    finally:
        receiver.stop()
        publisher.stop()
        publisher.join()
        cv2.destroyAllWindows()
