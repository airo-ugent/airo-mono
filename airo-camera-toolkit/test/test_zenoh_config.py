"""Tests for the Zenoh session configuration used by the multiprocess module."""

import json

import pytest

pytest.importorskip("zenoh", reason="eclipse-zenoh not installed")

from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions  # noqa: E402

_ROUTER = "tcp/192.168.0.10:7447"


def test_default_config_is_confined_to_localhost():
    """Without a router, sessions must not scout or listen beyond the local host.

    Zenoh's default config scouts over multicast on every interface, which would
    let two machines on one network that share a namespace consume each other's frames.
    """
    conf = ZenohOptions().config()
    assert json.loads(conf.get_json("scouting/multicast/interface")) == "127.0.0.1"
    assert json.loads(conf.get_json("listen/endpoints")) == ["tcp/127.0.0.1:0"]


def test_router_endpoint_disables_multicast_and_connects_to_the_router():
    conf = ZenohOptions(router_endpoint=_ROUTER).config()
    assert json.loads(conf.get_json("scouting/multicast/enabled")) is False
    assert json.loads(conf.get_json("connect/endpoints")) == [_ROUTER]


@pytest.mark.parametrize("shm", [False, True])
def test_shared_memory_follows_the_option(shm):
    conf = ZenohOptions(shm=shm).config()
    assert json.loads(conf.get_json("transport/shared_memory/enabled")) is shm


def test_shared_memory_is_disabled_by_default():
    conf = ZenohOptions().config()
    assert json.loads(conf.get_json("transport/shared_memory/enabled")) is False
