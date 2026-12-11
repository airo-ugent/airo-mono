"""Opening the Zenoh sessions used by the multiprocess publishers and receivers."""

import json
import os
import threading
from dataclasses import dataclass

import zenoh
from loguru import logger

_LOCALHOST = "127.0.0.1"


@dataclass(frozen=True)
class ZenohOptions:
    """How the multiprocess publishers and receivers connect to each other.

    Pass the same options to a publisher and to its receivers. By default, sessions stay on the local
    host and frames are copied.

    Attributes:
        shm: Whether to use the Zenoh shared memory transport on the local host. It needs a large
            enough ``ulimit -l``, see the multiprocess README.
        router_endpoint: Endpoint of a Zenoh router to connect through, e.g. ``"tcp/192.168.0.10:7447"``,
            for communication across hosts.
    """

    shm: bool = False
    router_endpoint: str | None = None

    def config(self) -> zenoh.Config:
        """The Zenoh configuration that implements these options."""
        conf = zenoh.Config()
        conf.insert_json5("transport/shared_memory/enabled", json.dumps(self.shm))

        if self.router_endpoint is None:
            conf.insert_json5("scouting/multicast/interface", json.dumps(_LOCALHOST))
            conf.insert_json5("listen/endpoints", json.dumps([f"tcp/{_LOCALHOST}:0"]))
        else:
            logger.info(f"Using Zenoh router at {self.router_endpoint}; frames may travel over the network.")
            conf.insert_json5("scouting/multicast/enabled", "false")
            conf.insert_json5("connect/endpoints", json.dumps([self.router_endpoint]))

        return conf


# The publishers and receivers of a process share one session for each set of options, as Zenoh advises.
# The process id is part of the key because a forked child must not reuse the session of its parent.
_sessions: dict[tuple[int, ZenohOptions], tuple[zenoh.Session, int]] = {}
_sessions_lock = threading.Lock()


def acquire_session(options: ZenohOptions) -> zenoh.Session:
    """Return this process's session for *options*, opening it if no publisher or receiver uses it yet.

    Every call must be paired with a call to :func:`release_session` with the same options.
    """
    key = (os.getpid(), options)
    with _sessions_lock:
        if key in _sessions:
            session, users = _sessions[key]
        else:
            session, users = zenoh.open(options.config()), 0
        _sessions[key] = (session, users + 1)
        return session


def release_session(options: ZenohOptions) -> None:
    """Give back a session from :func:`acquire_session`, closing it once nothing uses it anymore."""
    key = (os.getpid(), options)
    with _sessions_lock:
        session, users = _sessions[key]
        if users > 1:
            _sessions[key] = (session, users - 1)
            return
        del _sessions[key]
    session.close()
