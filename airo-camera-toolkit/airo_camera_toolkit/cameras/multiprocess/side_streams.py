"""Data published on its own key expression next to a camera's frames, such as a point cloud.

Publishing such data separately lets receivers that do not need it skip receiving it. Each kind of
side stream has a publisher half, registered with a :class:`BaseCameraPublisher`, and a receiver
half, registered with a :class:`BaseCameraReceiver`. Both use the key expression
``<namespace><key_suffix>``.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Generic

from airo_camera_toolkit.cameras.multiprocess.frame_data import Frame, FrameLayout
from airo_camera_toolkit.cameras.multiprocess.zenoh_reader import ZenohReader
from airo_typing import CameraResolutionType


class SideStream:
    """What both halves of a side stream share: the key expression it is published on."""

    key_suffix: ClassVar[str]

    @classmethod
    def key_expr(cls, namespace: str) -> str:
        """The key expression of this stream for the camera published on *namespace*."""
        return f"{namespace}{cls.key_suffix}"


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
    """The receiver half of a side stream."""

    # Set by the receiver, which owns the reader, after it declared it.
    reader: ZenohReader[Frame]
    # The message read by the last call to sync().
    last: Frame

    @abstractmethod
    def layout(self, resolution: CameraResolutionType) -> FrameLayout[Frame]:
        """The wire format expected on this stream's key expression."""

    def sync(
        self,
        frame_reader: ZenohReader[Any],
        frame: Any,
        frame_count: int,
        wait: Callable[[ZenohReader[Any], int], None],
    ) -> tuple[Any, int]:
        """Read this stream's latest message after the receiver has read *frame*.

        Args:
            frame_reader: Reader of the frames.
            frame: The frame read last from *frame_reader*.
            frame_count: The message count of *frame*.
            wait: ``wait(reader, after)`` blocks until *reader* has a message newer than message
                count *after*, raising a ``TimeoutError`` if it does not arrive in time.

        Returns:
            The ``(frame, frame_count)`` the receiver continues with, which a stream may move on to a
            newer frame to match its own message to it.
        """
        self.last, _ = self.reader.read()
        return frame, frame_count
