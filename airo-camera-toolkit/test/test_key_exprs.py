import pytest
from airo_camera_toolkit.cameras.multiprocess.key_exprs import (
    alive_key,
    frame_key,
    metadata_key,
    side_stream_key,
    validate_namespace,
)


def test_all_key_expressions_of_a_camera_live_below_its_namespace():
    keys = [frame_key("left"), metadata_key("left"), alive_key("left"), side_stream_key("left", "pointcloud")]
    assert all(key.startswith("left/") for key in keys)
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("namespace", ["camera", "lab/left_camera"])
def test_valid_namespaces_are_returned_unchanged(namespace):
    assert validate_namespace(namespace) == namespace


@pytest.mark.parametrize("namespace", ["", "/camera", "camera/", "cam*", "camera/**", "a?b", "a$*b", "a#b"])
def test_invalid_namespaces_are_rejected(namespace):
    with pytest.raises(ValueError, match="Invalid namespace"):
        validate_namespace(namespace)
