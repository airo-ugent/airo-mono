"""Data published on its own key expression next to a camera's frames, such as a point cloud.

Publishing such data separately lets receivers that do not need it skip receiving it. Each kind of
side stream has a publisher half, registered with a :class:`BaseCameraPublisher`, and a receiver
half, registered with a :class:`BaseCameraReceiver`. Both use the key expression
``<namespace>/<name>``, see :mod:`key_exprs`.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Generic

from airo_camera_toolkit.cameras.multiprocess.frame_data import Frame, FrameLayout
from airo_camera_toolkit.cameras.multiprocess.key_exprs import side_stream_key
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import ZenohReader
from airo_typing import CameraResolutionType


class SideStream:
    """What both halves of a side stream share: the key expression it is published on."""

    # The last part of the key expression, e.g. "pointcloud".
    name: ClassVar[str]

    @classmethod
    def key_expr(cls, namespace: str) -> str:
        """The key expression of this stream for the camera published on *namespace*."""
        return side_stream_key(namespace, cls.name)


class PublisherSideStream(SideStream, ABC, Generic[Frame]):
    """The publisher half of a side stream."""

    @abstractmethod
    def setup(self, resolution: CameraResolutionType) -> FrameLayout[Frame]:
        """Allocate the buffers for a camera with the given resolution, and return the wire format."""

    def due(self, frame_id: int) -> bool:
        """Whether to publish this stream for frame *frame_id*. Streams are published every frame by default."""
        return True

    @abstractmethod
    def capture(self, camera: Any, frame_id: int, frame_timestamp: float) -> Frame:
        """Retrieve this stream's data for the current frame from *camera*."""


class ReceiverSideStream(SideStream, ABC, Generic[Frame]):
    """The receiver half of a side stream.

    A stream holds no state of its own: the receiver owns the reader of the stream and keeps the message that
    :meth:`sync` returned, so a stream object can be used by any receiver.
    """

    # Whether sync() picks the message that belongs to the frame, which may move the frame on. A receiver
    # accepts at most one such stream, because moving the frame on would undo the match of another one.
    matches_frames: ClassVar[bool] = False

    @abstractmethod
    def layout(self, resolution: CameraResolutionType) -> FrameLayout[Frame]:
        """The wire format expected on this stream's key expression."""

    def sync(
        self,
        reader: ZenohReader[Frame],
        frame_reader: ZenohReader[Any],
        frame: Any,
        frame_count: int,
        wait: Callable[[ZenohReader[Any], int], None],
    ) -> tuple[Any, int, Frame]:
        """Read this stream's latest message after the receiver has read *frame*.

        Args:
            reader: Reader of this stream's messages.
            frame_reader: Reader of the frames.
            frame: The frame read last from *frame_reader*.
            frame_count: The message count of *frame*.
            wait: ``wait(reader, after)`` blocks until *reader* has a message newer than message
                count *after*, raising a ``TimeoutError`` if it does not arrive in time.

        Returns:
            The ``(frame, frame_count, message)`` the receiver continues with. A stream with
            ``matches_frames`` may move on to a newer frame to match its message to it.
        """
        message, _ = reader.read()
        return frame, frame_count, message
