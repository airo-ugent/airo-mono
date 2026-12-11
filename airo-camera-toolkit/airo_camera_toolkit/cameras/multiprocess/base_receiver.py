"""Base class for multiprocess camera receivers."""

from abc import ABC
from typing import Any, ClassVar, Self, Sequence

import zenoh
from airo_camera_toolkit.cameras.multiprocess.frame_data import Frame, FrameLayout, PublisherMetadata, RGBFrameBuffer
from airo_camera_toolkit.cameras.multiprocess.key_exprs import frame_key, metadata_key, validate_namespace
from airo_camera_toolkit.cameras.multiprocess.side_streams import ReceiverSideStream
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import DEFAULT_FIRST_MESSAGE_TIMEOUT, ZenohReader, query_one
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions, acquire_session, release_session
from airo_camera_toolkit.interfaces import RGBCamera
from airo_typing import CameraResolutionType
from loguru import logger


class BaseCameraReceiver(RGBCamera, ABC):
    """Base class for camera receivers that read frame data published over Zenoh.

    You must call :meth:`stop` when you are done with a receiver (or use it as a context manager):
    the subscriber threads of Zenoh are not daemon threads, so a receiver that is never stopped keeps
    the Python interpreter from exiting. The receivers of a process share one Zenoh session, which
    closes with the last receiver.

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
        namespace: str,
        block_until_new_frame: bool = True,
        timeout: float | None = DEFAULT_FIRST_MESSAGE_TIMEOUT,
        side_streams: Sequence[ReceiverSideStream[Any]] = (),
        zenoh_options: ZenohOptions = ZenohOptions(),
    ) -> None:
        """Initialize the camera receiver.

        Args:
            namespace: Name of the camera (the ``namespace`` of the publisher)
            block_until_new_frame: Whether to block until a new frame is available
            timeout: Maximum seconds to wait for the publisher to send its first
                message, for each of the key expressions this receiver subscribes
                to, and for a new frame in :meth:`grab_images` when
                *block_until_new_frame* is set.  ``None`` waits indefinitely, so
                ``grab_images()`` then blocks forever if the publisher stops.
            side_streams: Data the publisher publishes on its own key expression, to receive next to the frames.
                At most one of them may match its messages to the frames, as the point cloud does.
            zenoh_options: How to connect to the publisher, which must use the same options. With
                ``shm`` disabled here, frames the publisher sends through shared memory are copied.

        Raises:
            TimeoutError: If the publisher does not publish within *timeout*.
            ValueError: If *namespace* is not valid, or more than one side stream matches the frames.
        """
        super().__init__()

        if sum(stream.matches_frames for stream in side_streams) > 1:
            raise ValueError("At most one side stream can match its messages to the frames.")
        self._namespace = validate_namespace(namespace)
        self._block_until_new_frame = block_until_new_frame
        self._timeout = timeout
        self._side_streams = list(side_streams)
        self._zenoh_options = zenoh_options
        self._reader: ZenohReader[Any] | None = None
        # Every reader declared with _declare_reader(), undeclared by stop().
        self._readers: list[ZenohReader[Any]] = []
        self._side_readers: list[tuple[ReceiverSideStream[Any], ZenohReader[Any]]] = []
        # The frame and side stream messages read by the last grab_images(); the constructor grabs the first.
        self._last_frame: Any = None
        self._side_messages: dict[ReceiverSideStream[Any], Any] = {}
        # Open while connected; None once stopped.
        self._session: zenoh.Session | None = None

        self._connect()

    def _connect(self) -> None:
        """Open a Zenoh session, read the static camera information and subscribe.

        Raises:
            TimeoutError: If the publisher does not publish within the
                receiver's timeout.
        """
        self._session = acquire_session(self._zenoh_options)

        try:
            self._metadata = self._read_metadata()
            self._resolution = self._metadata.resolution
            self._fps = int(self._metadata.fps)
            self._setup_readers(self._resolution)
            self.grab_images()
        except BaseException:
            # A receiver whose constructor raised cannot be stopped by its caller.
            self.stop()
            raise

    def reconnect(self) -> None:
        """Re-establish the connection to the publisher.

        Stops the receiver, connects it again and reads the publisher's
        resolution and fps again.

        Arrays retrieved before this call keep pointing at their own payload and
        stay valid.

        Raises:
            TimeoutError: If the publisher does not publish within the
                receiver's timeout.
        """
        self.stop()
        self._connect()

    def _setup_readers(self, resolution: CameraResolutionType) -> None:
        """Subscribe to the frames and to the side streams."""
        self._reader = self._declare_reader(frame_key(self._namespace), self._frame_type.layout(*resolution))
        # Message count of the frame in self._last_frame; 0 means "nothing read yet".
        self._consumed_count = 0

        for stream in self._side_streams:
            key_expr = stream.key_expr(self._namespace)
            self._side_readers.append((stream, self._declare_reader(key_expr, stream.layout(resolution))))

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
        key_expr = metadata_key(self._namespace)
        logger.info(f"Reading publisher metadata from {key_expr}")
        metadata = PublisherMetadata.from_json(query_one(self._open_session, key_expr, timeout=self._timeout).decode())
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
        for stream, stream_reader in self._side_readers:
            self._last_frame, self._consumed_count, self._side_messages[stream] = stream.sync(
                stream_reader, reader, self._last_frame, self._consumed_count, self._wait_for_message
            )

    def _side_message(self, stream: ReceiverSideStream[Frame]) -> Frame:
        """The message of *stream* that belongs to the frame read last."""
        return self._side_messages[stream]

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
        """Undeclare the readers and give back the Zenoh session.

        Call this when you are done with the receiver, or use the receiver as a context manager.
        Safe to call more than once. After stopping, :meth:`grab_images` raises until
        :meth:`reconnect` is called.
        """
        if self._session is None:
            return
        for reader in self._readers:
            reader.stop()
        self._readers.clear()
        self._side_readers.clear()
        self._side_messages.clear()
        self._reader = None
        self._session = None
        release_session(self._zenoh_options)

    @property
    def _open_session(self) -> zenoh.Session:
        if self._session is None:
            raise RuntimeError("This receiver was stopped; call reconnect() to use it again.")
        return self._session

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
