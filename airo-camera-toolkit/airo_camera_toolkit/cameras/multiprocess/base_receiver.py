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
    """Base class for camera receivers that read the frames of a publisher over Zenoh.

    Call :meth:`stop` when you are done, or use the receiver as a context manager. Otherwise the
    subscriber threads of Zenoh keep the interpreter from exiting.

    The arrays returned by the ``retrieve_*`` methods are read-only views into the received frame.
    Call ``.copy()`` on one to modify it.

    Subclasses set ``_frame_type`` to the frame buffer of their publisher. Data on its own key
    expression, such as a point cloud, is received with ``side_streams``.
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
        """Connect to the publisher and grab the first frame.

        Args:
            namespace: Name of the camera, as given to its publisher.
            block_until_new_frame: Whether :meth:`grab_images` waits for a new frame.
            timeout: Maximum seconds to wait for the publisher to start, and for a new frame in
                :meth:`grab_images`. ``None`` waits indefinitely.
            side_streams: Streams the publisher publishes next to the frames. At most one may match
                its messages to the frames by id.
            zenoh_options: How to connect to the publisher. Use the same options as the publisher.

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
        self._readers: list[ZenohReader[Any]] = []
        self._side_readers: list[tuple[ReceiverSideStream[Any], ZenohReader[Any]]] = []
        self._last_frame: Any = None
        self._side_messages: dict[ReceiverSideStream[Any], Any] = {}
        self._session: zenoh.Session | None = None

        self._connect()

    def _connect(self) -> None:
        """Read the camera information of the publisher, subscribe, and grab the first frame."""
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
        """Stop the receiver and connect it again, for example after the publisher restarted.

        Arrays retrieved before this call stay valid.

        Raises:
            TimeoutError: If the publisher does not publish within the receiver's timeout.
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
        """Subscribe to *key_expr*, if the publisher writes frames with *layout* to it.

        Raises:
            ValueError: If the publisher does not publish on *key_expr*, or with a different layout.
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
        """Read the latest frame of the publisher, and wait for a new one if ``block_until_new_frame`` is set.

        Raises:
            RuntimeError: If the receiver is stopped.
            TimeoutError: If no new frame arrives within the timeout. The publisher probably stopped
                or restarted: call :meth:`reconnect`.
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
        """Unsubscribe and give back the Zenoh session. Safe to call more than once.

        :meth:`grab_images` raises until :meth:`reconnect` is called.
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
