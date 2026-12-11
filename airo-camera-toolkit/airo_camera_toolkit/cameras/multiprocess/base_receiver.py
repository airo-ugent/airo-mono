"""Base class for multiprocess camera receivers."""

from abc import ABC
from typing import Any, ClassVar, Self, Sequence

import zenoh
from airo_camera_toolkit.cameras.multiprocess.frame_data import Frame, FrameLayout, PublisherMetadata, RGBFrameBuffer
from airo_camera_toolkit.cameras.multiprocess.side_streams import ReceiverSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import (
    DEFAULT_FIRST_MESSAGE_TIMEOUT,
    ZenohReader,
    receive_one,
)
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions
from airo_camera_toolkit.interfaces import RGBCamera
from airo_typing import CameraResolutionType
from loguru import logger


class BaseCameraReceiver(RGBCamera, ABC):
    """Base class for camera receivers that read frame data published over Zenoh.

    Each receiver owns a Zenoh session. You must call :meth:`stop` when you are done with a
    receiver (or use it as a context manager): the session's subscriber threads are not daemon
    threads, so a receiver that is never stopped keeps the Python interpreter from exiting.

    The arrays returned by the ``retrieve_*`` methods are read-only views into
    the last received frame, so they are not copied out of the payload.  Call
    ``.copy()`` on one if you need to modify it in place.  Views from a previous
    ``grab_images()`` stay valid, since each frame keeps its own payload alive.

    Subclasses should set ``_frame_type`` to the frame buffer their publisher publishes. Data the
    publisher publishes on its own key expression, such as a point cloud, is received by the
    :class:`ReceiverSideStream` instances passed as ``side_streams``.
    """

    _frame_type: ClassVar[type[RGBFrameBuffer]]

    def __init__(
        self,
        shared_memory_namespace: str,
        block_until_new_frame: bool = True,
        timeout: float | None = DEFAULT_FIRST_MESSAGE_TIMEOUT,
        side_streams: Sequence[ReceiverSideStream[Any]] = (),
        zenoh_options: ZenohOptions = ZenohOptions(),
    ) -> None:
        """Initialize the camera receiver.

        Args:
            shared_memory_namespace: Zenoh key expression the publisher publishes on (the
                ``shared_memory_namespace`` of the publisher)
            block_until_new_frame: Whether to block until a new frame is available
            timeout: Maximum seconds to wait for the publisher to send its first
                message, for each of the key expressions this receiver subscribes
                to, and for a new frame in :meth:`grab_images` when
                *block_until_new_frame* is set.  ``None`` waits indefinitely, so
                ``grab_images()`` then blocks forever if the publisher stops.
            side_streams: Data the publisher publishes on its own key expression, to receive next to the frames.
            zenoh_options: How to connect to the publisher, which must use the same options. With
                ``shm`` disabled here, frames the publisher sends through shared memory are copied.

        Raises:
            TimeoutError: If the publisher does not publish within *timeout*.
        """
        super().__init__()

        self._shared_memory_namespace = shared_memory_namespace
        self._block_until_new_frame = block_until_new_frame
        self._timeout = timeout
        self._side_streams = list(side_streams)
        self._zenoh_options = zenoh_options
        self._reader: ZenohReader[Any] | None = None
        # Every reader declared with _declare_reader(), undeclared by stop().
        self._readers: list[ZenohReader[Any]] = []
        # The frame read by the last grab_images(); the constructor grabs the first one.
        self._last_frame: Any = None
        # Open while connected; None once stopped.
        self._session: zenoh.Session | None = None

        self._connect()

    def _connect(self) -> None:
        """Open a Zenoh session, read the static camera information and subscribe.

        Raises:
            TimeoutError: If the publisher does not publish within the
                receiver's timeout.
        """
        # Open a Zenoh session for receiving
        # The receiver keeps SHM enabled when the publisher does, or it would not receive SHM frames
        # without a copy. It does not allocate a pool, so it skips the publisher's "SHM is off" warning.
        self._session = zenoh.open(self._zenoh_options.config())

        try:
            # Read static camera information
            self._metadata = self._read_metadata()
            self._resolution = self._metadata.resolution
            self._fps = int(self._metadata.fps)

            # Set up the frame reader
            self._setup_frame_reader(self._resolution)

            # Grab first frame
            self.grab_images()
        except BaseException:
            # If any exception occurs, clean up here.
            self.stop()
            raise

    def reconnect(self) -> None:
        """Re-establish the connection to the publisher.

        Closes the Zenoh session, opens a new one and reads the publisher's
        resolution and fps again.

        Arrays retrieved before this call keep pointing at their own payload and
        stay valid.

        Raises:
            TimeoutError: If the publisher does not publish within the
                receiver's timeout.
        """
        self.stop()
        self._connect()

    def _setup_frame_reader(self, resolution: CameraResolutionType) -> None:
        """Set up the main frame data reader."""
        self._reader = self._declare_reader(self._shared_memory_namespace, self._frame_type.layout(*resolution))
        # Message count of the frame in self._last_frame; 0 means "nothing read yet".
        self._consumed_count = 0

        for stream in self._side_streams:
            key_expr = stream.key_expr(self._shared_memory_namespace)
            stream.reader = self._declare_reader(key_expr, stream.layout(resolution))

    def _declare_reader(self, key_expr: str, layout: FrameLayout[Frame]) -> ZenohReader[Frame]:
        """Subscribe to *key_expr*, after checking that the publisher writes frames with *layout* to it.

        The reader is undeclared by :meth:`stop`.

        Raises:
            ValueError: If the publisher does not publish on *key_expr*, or with a different layout,
                which means this receiver was configured differently from the publisher.
        """
        self._metadata.check_stream(key_expr, layout)
        reader = ZenohReader(self._open_session, key_expr, layout.deserialize, timeout=self._timeout)
        self._readers.append(reader)
        return reader

    def _read_metadata(self) -> PublisherMetadata:
        """Read the resolution, fps and stream layouts announced by the publisher."""
        key_expr = f"{self._shared_memory_namespace}_metadata"
        logger.info(f"Reading publisher metadata from {key_expr}")
        metadata = PublisherMetadata.from_json(
            receive_one(self._open_session, key_expr, timeout=self._timeout).decode()
        )
        logger.info(f"Camera resolution: {metadata.resolution}, FPS: {metadata.fps}")
        return metadata

    @property
    def fps(self) -> int:
        """The frames per second of the camera."""
        return self._fps

    @property
    def resolution(self) -> CameraResolutionType:
        """The resolution of the camera."""
        return self._resolution

    def get_current_timestamp(self) -> float:
        """Get the timestamp of the current frame."""
        return self._last_frame.frame_timestamp.item()

    def get_current_frame_id(self) -> int:
        """Get the frame ID of the current frame."""
        return self._last_frame.frame_id.item()

    def grab_images(self) -> None:
        """Read the latest frame published by the publisher.

        When ``block_until_new_frame`` is set, this blocks until a message newer
        than the one currently held is available.

        Raises:
            RuntimeError: If the receiver has been stopped.
            TimeoutError: If no newer frame arrives within the receiver's
                timeout. This implies a stopped or restarted publisher; you
                can call :meth:`reconnect` to re-establish the connection.
        """
        reader = self._reader
        if reader is None:
            raise RuntimeError("This receiver was stopped; call reconnect() to use it again.")

        if self._block_until_new_frame:
            self._wait_for_message(reader, self._consumed_count)
        self._last_frame, self._consumed_count = reader.read()
        for stream in self._side_streams:
            self._last_frame, self._consumed_count = stream.sync(
                reader, self._last_frame, self._consumed_count, self._wait_for_message
            )

    def _wait_for_message(self, reader: ZenohReader[Any], after: int) -> None:
        """Block until *reader* has a message newer than message count *after*.

        Raises:
            TimeoutError: If none arrives within the receiver's timeout.
        """
        if not reader.wait_for_message(after=after, timeout=self._timeout):
            raise TimeoutError(
                f"No new message on '{reader.key_expr}' within {self._timeout}s. "
                "Is the publisher still running? Call reconnect() to re-establish the connection."
            )

    def stop(self) -> None:
        """Undeclare the readers and close the Zenoh session.

        Call this when you are done with the receiver, or use the receiver as a context manager.
        Safe to call more than once. After stopping, :meth:`grab_images` raises until
        :meth:`reconnect` is called.
        """
        if self._session is None:
            return
        for reader in self._readers:
            reader.stop()
        self._readers.clear()
        self._reader = None
        self._session.close()
        self._session = None

    @property
    def _open_session(self) -> zenoh.Session:
        if self._session is None:
            raise RuntimeError("This receiver was stopped; call reconnect() to use it again.")
        return self._session

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
