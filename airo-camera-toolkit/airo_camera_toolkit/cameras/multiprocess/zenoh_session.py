"""Opening the Zenoh sessions used by the multiprocess publishers and receivers."""

import json
from dataclasses import dataclass

import zenoh
from loguru import logger

_LOCALHOST = "127.0.0.1"


@dataclass(frozen=True)
class ZenohOptions:
    """How the multiprocess publishers and receivers connect to each other.

    Pass the same options to a publisher and to its receivers.

    By default, sessions are confined to the local host, and frames are copied. You can opt in to
    cross-host communication through a Zenoh router with ``router_endpoint``, and to the shared
    memory transport, which reduces latency further on the local host, with ``shm``. Shared memory
    is not available across hosts.

    Attributes:
        shm: Whether to enable the Zenoh shared memory transport. Publishers then allocate their
            frames from a pool of locked memory, which needs a large enough ``ulimit -l``; see the
            multiprocess README.
        router_endpoint: Zenoh endpoint of a router to connect to, e.g. ``"tcp/192.168.0.10:7447"``.
            When ``None``, the session is restricted to the local host.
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
