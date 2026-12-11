import multiprocessing
import time
from multiprocessing.context import SpawnProcess

import loguru
from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgb_camera import MultiprocessRGBReceiver
from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgbd_camera import MultiprocessRGBDReceiver
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.image_transforms.image_transform import ImageTransform
from airo_camera_toolkit.utils.image_converter import ImageConverter

logger = loguru.logger


class MultiprocessRGBRerunLogger(SpawnProcess):
    """Logs the frames of a :class:`MultiprocessRGBPublisher` to Rerun, from its own process.

    Args:
        namespace: Name of the camera, the ``namespace`` of its publisher.
        rerun_application_id: Application id to initialize Rerun with.
        image_transform: Transform to apply to every image before it is logged.
        entity_path: Rerun entity path of the images. By default, the namespace.
        zenoh_options: How to connect to the publisher, which must use the same options.
    """

    def __init__(
        self,
        namespace: str,
        rerun_application_id: str = "rerun",
        image_transform: ImageTransform | None = None,
        entity_path: str | None = None,
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        super().__init__(daemon=True)
        self._namespace = namespace
        self._zenoh_options = zenoh_options
        self.shutdown_event = multiprocessing.Event()
        self._rerun_application_id = rerun_application_id
        self._image_transform = image_transform

        # If the entity path is not given, we use the `_namespace` value as entity path (maintaining backwards compatibility).
        self._entity_path = entity_path if entity_path is not None else namespace

    def _log_rgb_image(self) -> None:
        import rerun as rr

        image = self._receiver.retrieve_rgb_image()
        # This randomly fails, just don't log an image if it does
        try:
            image_bgr = ImageConverter.from_numpy_format(image).image_in_opencv_format
        except (TypeError, IndexError) as e:
            logger.warning(f"Failed to convert image to OpenCV format: {e}. Continuing without logging.")
            return
        image_rgb = image_bgr[:, :, ::-1]
        if self._image_transform is not None:
            image_rgb = self._image_transform.transform_image(image_rgb)

        rr.log(self._entity_path, rr.Image(image_rgb).compress(jpeg_quality=90))

    def run(self) -> None:
        """main loop of the process, runs until the process is terminated"""
        import rerun as rr

        rr.init(self._rerun_application_id)
        rr.connect_grpc()

        with MultiprocessRGBReceiver(self._namespace, zenoh_options=self._zenoh_options) as self._receiver:
            while not self.shutdown_event.is_set():
                self._receiver.grab_images()
                self._log_rgb_image()

    def stop(self) -> None:
        self.shutdown_event.set()


class MultiprocessRGBDRerunLogger(MultiprocessRGBRerunLogger):
    """Logs the color and depth images of a :class:`MultiprocessRGBDPublisher` to Rerun, from its own process.

    Takes the arguments of :class:`MultiprocessRGBRerunLogger`, and ``entity_path_depth``, the Rerun entity path
    of the depth images. By default, the entity path of the color images with ``_depth`` appended.
    """

    def __init__(
        self,
        namespace: str,
        rerun_application_id: str = "rerun",
        image_transform: ImageTransform | None = None,
        entity_path: str | None = None,
        entity_path_depth: str | None = None,
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        super().__init__(
            namespace,
            rerun_application_id,
            image_transform,
            entity_path,
            zenoh_options,
        )

        self._entity_path_depth = entity_path_depth if entity_path_depth is not None else f"{self._entity_path}_depth"

    def _log_depth_image(self) -> None:
        import rerun as rr

        if not isinstance(self._receiver, MultiprocessRGBDReceiver):
            raise TypeError("Receiver is not a MultiprocessRGBDReceiver")

        depth_image = self._receiver.retrieve_depth_image()
        if self._image_transform is not None:
            depth_image = self._image_transform.transform_image(depth_image)
        rr.log(self._entity_path_depth, rr.Image(depth_image).compress(jpeg_quality=90))

    def run(self) -> None:
        """main loop of the process, runs until the process is terminated"""
        import rerun

        rerun.init(self._rerun_application_id)
        rerun.connect_grpc()

        with MultiprocessRGBDReceiver(self._namespace, zenoh_options=self._zenoh_options) as self._receiver:
            while not self.shutdown_event.is_set():
                self._receiver.grab_images()
                self._log_rgb_image()
                self._log_depth_image()

    def stop(self) -> None:
        self.shutdown_event.set()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    rerun_logger = MultiprocessRGBDRerunLogger("camera")
    rerun_logger.start()
    time.sleep(10)
    rerun_logger.stop()
