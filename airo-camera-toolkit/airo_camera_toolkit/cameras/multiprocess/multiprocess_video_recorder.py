import datetime
import multiprocessing
import os
import time
from multiprocessing.context import SpawnProcess

import cv2
from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgb_camera import MultiprocessRGBReceiver
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.image_transforms.image_transform import ImageTransform
from loguru import logger


class MultiprocessVideoRecorder(SpawnProcess):
    """Records the frames of a :class:`MultiprocessRGBPublisher` to a video file, from its own process.

    Args:
        namespace: Name of the camera, the ``namespace`` of its publisher.
        video_path: Where to save the video. By default, a time-stamped file in ``output/``.
        image_transform: Transform to apply to every image before it is recorded.
        fill_missing_frames: Whether to repeat the previous image for every frame that was missed.
        zenoh_options: How to connect to the publisher, which must use the same options.
    """

    def __init__(
        self,
        namespace: str,
        video_path: str | None = None,
        image_transform: ImageTransform | None = None,
        fill_missing_frames: bool = True,
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        super().__init__(daemon=True)

        self._namespace = namespace
        self._image_transform = image_transform
        self._zenoh_options = zenoh_options
        self.recording_finished_event = multiprocessing.get_context("spawn").Event()
        self.shutdown_event = multiprocessing.get_context("spawn").Event()
        self.fill_missing_frames = fill_missing_frames

        if video_path is None:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            # - instead of : because : in file name can give problems
            timestamp = datetime.datetime.now().strftime("%H-%M-%S-%f")[:-3]
            video_name = f"{timestamp}.mp4"
            video_path = os.path.join(output_dir, video_name)
            video_path = os.path.abspath(video_path)

        self._video_path = video_path

    def run(self) -> None:
        """main loop of the process, runs until the process is terminated"""
        import ffmpegcv  # type: ignore

        with MultiprocessRGBReceiver(self._namespace, zenoh_options=self._zenoh_options) as receiver:
            camera_fps = receiver.fps
            camera_period = 1 / camera_fps

            video_writer = ffmpegcv.VideoWriter(self._video_path, "hevc", camera_fps)

            logger.info(f"Recording video to {self._video_path}")

            receiver.grab_images()
            image_previous = receiver.retrieve_rgb_image_as_int()
            timestamp_prev_frame = receiver.get_current_timestamp()
            n_consecutive_frames_dropped = 0

            while not self.shutdown_event.is_set():
                receiver.grab_images()
                timestamp_receiver = receiver.get_current_timestamp()
                image_rgb_new = receiver.retrieve_rgb_image_as_int()

                timestamp_difference = timestamp_receiver - timestamp_prev_frame
                missed_frames = int(timestamp_difference / camera_period) - 1

                if missed_frames > 0:
                    logger.warning(
                        f"Missed {missed_frames} frames (fill_missing_frames = {self.fill_missing_frames})."
                    )

                    if self.fill_missing_frames:
                        image_fill = cv2.cvtColor(image_previous, cv2.COLOR_RGB2BGR)
                        for _ in range(missed_frames):
                            video_writer.write(image_fill)
                            n_consecutive_frames_dropped += 1

                timestamp_prev_frame = timestamp_receiver
                image_previous = image_rgb_new

                image = cv2.cvtColor(image_rgb_new, cv2.COLOR_RGB2BGR)

                # Known bug: vertical images still give horizontal videos
                if self._image_transform is not None:
                    image = self._image_transform.transform_image(image)

                video_writer.write(image)

            logger.info("Video recorder has detected shutdown event. Releasing video_writer.")
            video_writer.release()
            logger.info(f"Video saved to {self._video_path}")
            self.recording_finished_event.set()

    def stop(self) -> None:
        self.shutdown_event.set()
        wait_time = 10
        logger.info("Set video recording shutdown event, waiting...")
        successfully_stopped = self.recording_finished_event.wait(timeout=wait_time)
        if successfully_stopped:
            logger.success("Video recording stopped successfully.")
            return
        logger.error(
            f"Video recording did not stop within {wait_time:.2f} seconds, end of video might be "
            "lost/corrupted. This seems to happen when RAM is full."
        )


if __name__ == "__main__":
    """Records 10 seconds of video. Assumes there's being published to the "camera" namespace."""
    recorder = MultiprocessVideoRecorder("camera")
    recorder.start()
    time.sleep(10)
    recorder.stop()
