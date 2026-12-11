import pytest

pytest.importorskip("zenoh", reason="eclipse-zenoh not installed")

from airo_camera_toolkit.cameras.multiprocess.multiprocess_rgbd_camera import MultiprocessRGBDReceiver  # noqa: E402
from airo_camera_toolkit.cameras.multiprocess.pointcloud_stream import PointCloudReceiverStream  # noqa: E402
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import (  # noqa: E402
    ZenohOptions,
    acquire_session,
    release_session,
)


def test_users_in_a_process_share_one_session_until_the_last_one_releases_it():
    options = ZenohOptions()
    first = acquire_session(options)
    second = acquire_session(options)
    assert first is second

    release_session(options)
    assert not first.is_closed()
    release_session(options)
    assert first.is_closed()


def test_a_session_is_opened_again_after_the_last_user_released_it():
    options = ZenohOptions()
    first = acquire_session(options)
    release_session(options)
    second = acquire_session(options)
    try:
        assert second is not first
        assert not second.is_closed()
    finally:
        release_session(options)


def test_different_options_get_different_sessions():
    local, shm = ZenohOptions(), ZenohOptions(shm=True)
    local_session, shm_session = acquire_session(local), acquire_session(shm)
    try:
        assert local_session is not shm_session
    finally:
        release_session(local)
        release_session(shm)


def test_receiver_accepts_at_most_one_side_stream_that_matches_frames():
    with pytest.raises(ValueError, match="At most one side stream"):
        MultiprocessRGBDReceiver("camera", side_streams=[PointCloudReceiverStream()], timeout=0.1)
