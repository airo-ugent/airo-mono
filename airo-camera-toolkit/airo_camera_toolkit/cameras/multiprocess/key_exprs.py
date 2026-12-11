"""The Zenoh key expressions that a camera published on a namespace uses.

All of them live below the namespace, so ``<namespace>/**`` selects everything of one camera:

* ``<namespace>/frame``: the frames.
* ``<namespace>/metadata``: queried by receivers for the resolution, fps and wire formats.
* ``<namespace>/alive``: a liveliness token that exists while the publisher runs.
* ``<namespace>/<name>``: one for each side stream, e.g. ``<namespace>/pointcloud``.
"""

_WILDCARD_CHARACTERS = "*$?#"


def validate_namespace(namespace: str) -> str:
    """Return *namespace* if it can be used as the prefix of key expressions.

    Raises:
        ValueError: If it is empty, starts or ends with ``/``, or contains a Zenoh wildcard character.
    """
    if not namespace or namespace.startswith("/") or namespace.endswith("/"):
        raise ValueError(f"Invalid namespace '{namespace}': it must be non-empty and not start or end with '/'.")
    if any(character in namespace for character in _WILDCARD_CHARACTERS):
        raise ValueError(f"Invalid namespace '{namespace}': it must not contain any of {_WILDCARD_CHARACTERS!r}.")
    return namespace


def frame_key(namespace: str) -> str:
    """The key expression of the frames of the camera published on *namespace*."""
    return f"{namespace}/frame"


def metadata_key(namespace: str) -> str:
    """The key expression that the publisher on *namespace* answers queries for its metadata on."""
    return f"{namespace}/metadata"


def alive_key(namespace: str) -> str:
    """The key expression of the liveliness token of the publisher on *namespace*."""
    return f"{namespace}/alive"


def side_stream_key(namespace: str, name: str) -> str:
    """The key expression of the side stream *name* of the camera published on *namespace*."""
    return f"{namespace}/{name}"
