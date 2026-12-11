"""Base classes for multiprocess camera publishers and receivers."""

import itertools
import multiprocessing
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Sequence

import numpy as np
from airo_camera_toolkit.cameras.multiprocess.frame_data import (
    BaseFrameBuffer,
    Frame,
    FrameLayout,
    PublisherMetadata,
    RGBFrameBuffer,
)
from airo_camera_toolkit.cameras.multiprocess.key_exprs import alive_key, frame_key, metadata_key, validate_namespace
from airo_camera_toolkit.cameras.multiprocess.side_streams import PublisherSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions, acquire_session, release_session
from airo_camera_toolkit.cameras.multiprocess.zenoh_writer import ZenohWriter
from airo_camera_toolkit.interfaces import RGBCamera
from loguru import logger

# Seconds to wait for another publisher to answer that it is alive on the namespace.
_ALIVE_QUERY_TIMEOUT = 1.0


class BaseCameraPublisher(multiprocessing.context.Process, ABC):
    """Base class for camera publishers that publish frame data over Zenoh.

    The publisher runs in its own process. Frames are published with a ``ZenohWriter``, using
    shared memory transport if enabled in the ``zenoh_options``. The camera's resolution, fps and
    wire formats are answered to queries on ``<namespace>/metadata``, so receivers can start at any time.
    Use the ``spawn`` start method (``multiprocessing.set_start_method("spawn")``) when the parent process
    already uses Zenoh, CUDA or a ZED camera: none of them survives a ``fork``.

    Subclasses should set ``_frame_type`` to the frame buffer they publish, and implement
    ``_capture_fields()``, which retrieves the data of a single frame as the keyword arguments of
    that frame buffer. A subclass whose frame buffer extends its parent's adds its own fields to
    those of ``super()._capture_fields()``.

    Data that goes on its own key expression, such as a point cloud, is published by the
    :class:`PublisherSideStream` instances passed as ``side_streams``.
    """

    _frame_type: ClassVar[type[RGBFrameBuffer]]

    def __init__(
        self,
        camera_cls: type,
        camera_kwargs: dict | None = None,
        namespace: str = "camera",
        side_streams: Sequence[PublisherSideStream[Any]] = (),
        zenoh_options: ZenohOptions = ZenohOptions(),
    ):
        """Initialize the camera publisher.

        Args:
            camera_cls: The camera class to instantiate (e.g., Zed, RealSense)
            camera_kwargs: Keyword arguments to pass to the camera constructor
            namespace: Name of the camera. Its key expressions all start with ``<namespace>/``,
                see :mod:`key_exprs`.
            side_streams: Data to publish on its own key expression next to the frames.
            zenoh_options: How to connect to the receivers. Receivers need the same options.
        """
        super().__init__()

        self._camera_cls = camera_cls
        self._camera_kwargs = camera_kwargs or {}
        self._namespace = validate_namespace(namespace)
        self._side_streams = list(side_streams)
        self._zenoh_options = zenoh_options

        self.shutdown_event = multiprocessing.Event()
        # Filled in by _setup(), in the publisher process.
        self._writers: dict[str, ZenohWriter[Any]] = {}
        self._side_writers: list[tuple[PublisherSideStream[Any], ZenohWriter[Any]]] = []

    def _setup(self) -> None:
        """Instantiate the camera and declare the writers of the frames and the side streams.

        The camera must be instantiated in the publisher process to retrieve images.
        """
        logger.info(f"Instantiating a {self._camera_cls.__name__} camera.")
        self._camera = self._camera_cls(**self._camera_kwargs)

        if not isinstance(self._camera, RGBCamera):
            raise TypeError(f"camera_cls must be a subclass of RGBCamera, but is {self._camera_cls.__name__}")

        logger.info(f"Successfully instantiated a {self._camera_cls.__name__} camera.")
        # Intrinsics are static, and retrieving them can be costly (e.g. several SDK calls for a Zed).
        self._intrinsics = self._camera.intrinsics_matrix()

        self._writer = self._declare_writer(
            frame_key(self._namespace), self._frame_type.layout(*self._camera.resolution)
        )
        for stream in self._side_streams:
            layout = stream.setup(self._camera.resolution)
            key_expr = stream.key_expr(self._namespace)
            self._side_writers.append((stream, self._declare_writer(key_expr, layout)))

    def _declare_writer(self, key_expr: str, layout: FrameLayout[Frame]) -> ZenohWriter[Frame]:
        """Create a writer on *key_expr*, which :meth:`run` stops on shutdown and lists in the metadata."""
        writer = ZenohWriter(self._session, key_expr, layout, shm=self._zenoh_options.shm)
        self._writers[key_expr] = writer
        return writer

    def stop(self) -> None:
        """Signal the publisher to stop."""
        self.shutdown_event.set()

    def run(self) -> None:
        """Main loop of the publisher process."""
        logger.info(f"{self.__class__.__name__} process started.")
        self._session = acquire_session(self._zenoh_options)
        queryable = token = None

        try:
            self._setup()
            metadata_json = PublisherMetadata(
                resolution=(self._camera.resolution[0], self._camera.resolution[1]),
                fps=float(self._camera.fps),
                streams={key_expr: writer.layout.describe() for key_expr, writer in self._writers.items()},
            ).to_json()
            self._warn_if_namespace_is_taken()
            queryable = self._session.declare_queryable(
                metadata_key(self._namespace), lambda query: query.reply(query.key_expr, metadata_json)
            )
            token = self._session.liveliness().declare_token(alive_key(self._namespace))
            logger.info(f'{self.__class__.__name__} starting to publish to "{self._namespace}".')

            for frame_id in itertools.count():
                if self.shutdown_event.is_set():
                    break
                self._camera.grab_images()
                frame_timestamp = time.time()

                # Publish the side streams before the frame itself, so a receiver that has the frame
                # normally already has its side streams too.
                frame = self._frame_type(**BaseFrameBuffer.header(frame_id, frame_timestamp), **self._capture_fields())
                for stream, writer in self._side_writers:
                    # Capturing a side stream can be expensive, so skip it while nobody receives it.
                    if stream.due(frame_id) and writer.has_subscribers:
                        writer(stream.capture(self._camera, frame_id, frame_timestamp))
                self._writer(frame)

        except Exception as e:
            logger.error(f"Error in {self.__class__.__name__}: {e}")
            raise
        finally:
            for writer in self._writers.values():
                writer.stop()
            for declaration in (token, queryable):
                if declaration is not None:
                    declaration.undeclare()
            release_session(self._zenoh_options)
            logger.info(f"{self.__class__.__name__} process terminated.")

    def _warn_if_namespace_is_taken(self) -> None:
        """Log a warning if another publisher is alive on this namespace, as their frames would interleave."""
        replies = self._session.liveliness().get(alive_key(self._namespace), timeout=_ALIVE_QUERY_TIMEOUT)
        if any(reply.ok is not None for reply in replies):
            logger.warning(
                f"Another publisher seems to be running on namespace '{self._namespace}': "
                "receivers will get the frames of both. Use a different namespace for each camera."
            )

    @abstractmethod
    def _capture_fields(self) -> dict[str, np.ndarray]:
        """Capture the current camera frame and return the fields of ``_frame_type`` other than the header.

        **Important**: This should retrieve data using methods starting with `retrieve_`, not
        `get_`, since `grab_images()` has already been called by `run()` and calling a `get_`
        method would trigger an extra, unwanted frame capture.
        """
