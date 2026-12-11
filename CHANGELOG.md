# Changelog

All notable changes for the packages in the airo-mono repo are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses a [CalVer](https://calver.org/) versioning scheme with monthly releases, see [here](versioning.md)

## Unreleased

## 2026.12.1

Released: 2026-12-11

### Breaking changes
- `airo-camera-toolkit`: the `shared_memory_namespace` argument of the `multiprocess` publishers, receivers, recorder and loggers is renamed to `namespace`, and their key expressions now live below it (`<namespace>/frame`, `<namespace>/metadata`, `<namespace>/pointcloud`, ...), so that `<namespace>/**` selects one camera.
- `airo-camera-toolkit`: the `multiprocess` module now uses [Eclipse Zenoh](https://zenoh.io/) instead of `airo-ipc`/CycloneDDS. `eclipse-zenoh>=1.7.0` is installed as a dependency, `airo-ipc` is no longer required, and the wire format changed, so publishers and receivers must both be updated.
- `airo-camera-toolkit`: the `multiprocess` module's Zenoh sessions now stay on the local host. To publish and receive on different machines, run a Zenoh router and pass `ZenohOptions(router_endpoint="tcp/192.168.0.10:7447")` as `zenoh_options` to both the publishers and the receivers. The Zenoh shared memory transport is opt-in through `ZenohOptions(shm=True)`, because it needs a large enough `ulimit -l`; without it, frames are copied.
- `airo-camera-toolkit`: the `multiprocess` module's receivers now return read-only numpy arrays that view directly into the received payload instead of copies. This cuts the end-to-end latency of a FullHD RGBD frame from ~10.4 ms to ~6.6 ms, but code that writes into a retrieved image or depth map in place (e.g. `cv2.rectangle`) must now `.copy()` it first.
- `airo-camera-toolkit`: `Resize` now resizes with Pillow's bicubic interpolation instead of OpenCV's bilinear interpolation, which matches `airo-dataset-tools` and gives better quality when downscaling, but is roughly 10x slower (FullHD to 320x240). Use the new `FastResize` for the previous behavior, e.g. in real-time visualization.

### Added
- `airo-camera-toolkit`: Added `FastResize`, an OpenCV-based alternative to `Resize` that is at least 10x faster, for real-time visualization.
- `airo-camera-toolkit`: multiprocess camera receivers gained `reconnect()`, which connects to the publisher again and re-reads its resolution and fps, so a long-lived receiver survives a publisher restart (including one at a different resolution). `grab_images()` is now bounded by the receiver's `timeout` as well -- it previously blocked forever when the publisher stopped, restarted or became unreachable, since only the first message was bounded. See the [multiprocess README](airo-camera-toolkit/airo_camera_toolkit/cameras/multiprocess/README.md#surviving-a-publisher-restart).
- `airo-camera-toolkit`: multiprocess frame publishing now validates each field's dtype and shape against the frame buffer template, and deserialization rejects payloads of unexpected length, instead of silently producing corrupted frames.
- `airo-camera-toolkit`: multiprocess camera receivers gained a `stop()` method (and context manager support) to release their Zenoh session and subscribers.

### Fixed
- `airo-camera-toolkit`: importing `Zed` no longer fails with ZED SDK 5, where `sl.SPATIAL_MAPPING_RESOLUTION` and `sl.SPATIAL_MAPPING_RANGE` are named `sl.MAPPING_RESOLUTION` and `sl.MAPPING_RANGE`.

## 2026.12.0

Released: 2026-12-01

### Fixed
- `airo-robots`: `Fairino` motion commands could be rejected by the controller because they were sent with inconsistent targets. `move_to_joint_configuration` sent an all-zero Cartesian command point and `move_linear_to_tcp_pose` sent no joint solution. Both are now computed from the target with the controller's forward/inverse kinematics.
- `airo-robots`: `Fairino` motion commands now use the tool and user frame IDs that are active on the controller, instead of always using user frame 0.

## 2026.11.0

Released: 2026-11-27

### Added
- `airo-robots`: Added `Fairino`, a `PositionManipulator` implementation for Fairino FR3 robots using the official Fairino Python SDK (XML-RPC API). The SDK is not on PyPI and must be installed manually (see the `ImportError` message in `fairino.py`). Supports joint and Cartesian moves, servo control, controller-side IK/FK, freedrive (drag-teach), and payload/TCP offset configuration for external grippers (e.g., Halberd BLE). Unit conversions are handled at the SDK boundary (degrees ↔ radians, millimeters ↔ metres, percentages ↔ physical speeds). See [fairino_minimal_example.py](airo-robots/airo_robots/manipulators/hardware/examples/fairino_minimal_example.py).

## 2026.10.1

Released: 2026-10-12

### Breaking changes
- All packages: dropped Python 3.10 support as it has reached end of life status with the release of Python 3.15. airo-mono now requires Python 3.11 or 3.12. Newer versions may work but are not yet supported, because of some dependencies (like ur-rtde) not supporting them either. If you need Python 3.10 for your project, you can pin airo-mono dependencies to `2026.10.0`, e.g., `airo-robots<=2026.10.0`.

## 2026.10.0

Released: 2026-10-06

### Added
- `airo-camera-toolkit`: Added `Luxonis`, an `RGBDCamera` implementation for Luxonis OAK-D stereo cameras using `depthai` v3, with on-device depth aligned to the color image and a host-side colored point cloud. It is supported by `discover_camera` and the `--camera_brand luxonis` CLI option (e.g. for hand-eye calibration), and installed with `pip install "airo-camera-toolkit[luxonis]"`. See [luxonis_installation.md](airo-camera-toolkit/airo_camera_toolkit/cameras/luxonis/luxonis_installation.md).
- `airo-robots`: Added `HalberdBLEGripper`, a `ParallelPositionGripper` implementation for grippers built on the Dwengo Halberd (nRF52840) board running the `HalberdGripper` firmware library, controlled over Bluetooth Low Energy with the Airo Gripper Protocol. Also added `GenericHalberdGripper` for exotic (multi-axis) gripper designs. Firmware-declared sensor channels (force, pressure, ...) are streamed over a dedicated characteristic and exposed via `sensors`/`sensor_values`/`get_sensor(name)`. BLE support is installed with `pip install "airo-robots[halberd]"`. Grippers are identified by their user-assigned name and connecting fails loudly when multiple grippers share a name. See [halberd_ble.md](airo-robots/airo_robots/grippers/hardware/halberd_ble.md).

### Fixed
- `prepare-release.yaml`: The `Create version-bump PR` step no longer fails with a non-fast-forward push error when a `release/<version>` branch from a previous, abandoned run still exists on the remote. It now force-pushes and (re)creates the branch when there is no open PR for it, or when the open PR consists only of this workflow's own bot commits (so it's refreshed to pick up commits that landed on `main` while it was open); a PR containing any human commit is left untouched so manual edits are never clobbered.

## 2026.8.0

Released: 2026-08-17

### Added
- Documented the automated release workflow (`prepare-release.yaml` / `publish-release.yaml`, PyPI Trusted Publishing) in `docs/releasing.md`, and cross-referenced it from `docs/versioning.md`.
- `airo-robots`: Added `Fanuc`, a `PositionManipulator` implementation for FANUC robots using the [airo-fanuc](https://github.com/airo-ugent/airo-fanuc) driver (Stream Motion + RMI), installed with `pip install "airo-robots[fanuc]"`. The driver does no kinematics, so every Cartesian and kinematics method raises `NotImplementedError` and points at a numerical solver on a FANUC URDF; joint-space control, `get_tcp_pose` and `execute_trajectory` are supported. See [fanuc_setup.md](airo-robots/airo_robots/manipulators/hardware/fanuc_setup.md).
- `airo-robots`: Added `Robotiq2F85Fanuc`, a `ParallelPositionGripper` implementation for a Robotiq 2F-85 wired to a FANUC controller and actuated over the controller's registers. Only a few discrete openings and force classes are reachable, so `move` snaps a requested width to the nearest one, and everything needing feedback or a continuous setpoint raises `NotImplementedError`. See [fanuc_robotiq.md](airo-robots/airo_robots/grippers/hardware/fanuc_robotiq.md).
- `airo-robots`: Added `URrtdeTorque`, a subclass of `URrtde` that adds a joint-space torque control mode for UR e-series robots. Call `enable_torque_control()` to start a dedicated 500 Hz PD control process and set targets via the `target_joint_configuration` property; call `disable_torque_control()` to return to regular position control. The PD gains are tuned for a UR3e and can be overridden via the constructor. Requires `ur-rtde >= 1.6.0`, so that `airo-robots` dependency has been changed accordingly. See the [torque control guide](airo-robots/airo_robots/manipulators/hardware/universal_robots_torque_control.md) for usage, safety notes and tuning tips.

### Fixed
- `airo-robots`: `loguru` is now declared as a dependency. It was already imported by the shipped hardware implementations but only installed as a side effect of `airo-camera-toolkit`.

## 2026.7.0

Released: 2026-07-28

### Breaking changes
- `airo-dataset-tools`: `fiftyone` is no longer installed by default. Use `pip install "airo-dataset-tools[fiftyone]"` to include it. See the [README](airo-dataset-tools/README.md#fiftyone-installation) for details.
- `airo-dataset-tools`: `albumentations` is no longer installed by default. Use `pip install "airo-dataset-tools[augmentations]"` to include it. See the [README](airo-dataset-tools/README.md#augmentations-installation) for details.
- `airo-robots`: `airo-tulip` is no longer installed by default. Use `pip install "airo-robots[kelo]"` to include it.

### Added
- `airo-robots`: Added an optional `max_joint_torques` field to `ManipulatorSpecs` (in Nm, used as safety limits by `URrtdeTorque`).
- `airo-robots`: Added `PositionManipulator.start_freedrive`/`stop_freedrive` (a.k.a. teach mode / drag teach), implemented for `URrtde` and `RealmanControl`. The default implementation raises `NotImplementedError` for robots that don't support it.
- `airo-robots`: Added `RealmanControl.get_wrench`, which reads the RealMan end-effector six-axis force/torque sensor as a `[Fx, Fy, Fz, Mx, My, Mz]` numpy wrench (returns the tool/payload gravity-compensated external wrench by default, or the raw reading with `compensated=False`).
- `airo-robots`: Added `RealmanControl`, a `PositionManipulator` implementation for RealMan robots using the official Python API.
- Added `CLAUDE.md` with repo overview, setup instructions, coding conventions, and development workflow guidelines for Claude Code.
- `airo-dataset-tools`: `merge_coco_datasets` now supports nested image subdirectories — images are copied to the target preserving their relative directory structure.
- `airo-dataset-tools`: `CocoKeypointAnnotation` now auto-fills `num_keypoints` when the field is absent or `None` in the source data.
- `airo-dataset-tools`: `apply_transform_to_coco_dataset` now gracefully skips segmentation transformation when an annotation has an empty segmentation list (`[]`).
- Added easier imports for airo-camera-toolkit cameras. Now, instead of `from airo_camera_toolkit.cameras.opencv_videocapture.opencv_videocapture import OpenCVVideoCapture` you can just write `from airo_camera_toolkit.cameras import OpenCVVideoCapture`. Based on [PEP 562](https://peps.python.org/pep-0562/). Fixes the old issue [#122](https://github.com/airo-ugent/airo-mono/issues/122).

### Changed
- `airo-robots`: `URrtde`, `SchunkGripperProcess`, and `KELORobile` now raise an actionable `ImportError` (pointing at the right `pip install "airo-robots[...]"` extra) when their optional hardware SDK is missing, matching the existing `RealmanControl` behavior.

- `airo-camera-toolkit`: calibration code (`collect_calibration_data.py`, `hand_eye_calibration.py`) now calls `robot.start_freedrive()`/`robot.stop_freedrive()` instead of an `isinstance`-based dispatch that reached into `URrtde`/`RealmanControl` internals — also fixes `rm_start_drag_teach`/`rm_stop_drag_teach` error codes being silently discarded, and migrates `collect_calibration_data()`, which had been left calling `robot.rtde_control.teachMode()` directly.
- `airo-robots`: `RealmanControl.inverse_kinematics` now logs an actionable warning when a solve fails — it decodes the RealMan SDK result code (unreachable / over a joint limit / invalid orientation) and, for six-DOF arms, uses the all-solutions solver to report whether solutions exist but exceed a joint limit (naming the blocking joint) instead of only returning `None`.
- `airo-camera-toolkit`: migrated aruco detection to the new OpenCV 4.8+ API (`ArucoDetector`, `CharucoDetector`, `solvePnP`) — the legacy `detectMarkers` / `interpolateCornersCharuco` / `estimatePoseSingleMarkers` functions were only present in `opencv-contrib-python` and absent when `opencv-python-headless` (pulled in by fiftyone) overwrote the `cv2` module.

### Fixed
- CI: the mypy/pytest venv cache was keyed only on `**/setup.py`, so a change to a package's own source files (without touching its `setup.py`) let CI silently type-check/test against a stale installed copy of sibling packages. Broadened the cache key to also hash `**/*.py`.

- `airo-camera-toolkit`: `save_calibration_sample` no longer crashes for non-UR robots — it previously called UR-specific `robot.rtde_control.endTeachMode()`/`teachMode()` directly, so pressing `S` during `hand-eye-calibration` with `--robot_type realman` raised `AttributeError`. Teach mode start/stop is now dispatched per robot type and shared with `hand_eye_calibration.py`.
- `airo-camera-toolkit`: the `hand-eye-calibration` CLI command now actually exposes `--robot_type`. The handler accepted a `robot_type` parameter (to select `ur` or `realman`), but no matching `@click.option` was declared, so the value was unreachable from the CLI and always defaulted to `ur`.
- `airo-camera-toolkit`: `get_pose_of_charuco_board` now returns `None` instead of crashing when fewer than 6 charuco corners are detected (OpenCV's DLT algorithm requires at least 6 point correspondences). Fixes [#199](https://github.com/airo-ugent/airo-mono/issues/199).
- `airo-camera-toolkit`: `draw_frame_on_image` no longer crashes with `ValueError: bad argument to constructor` when the rotation part of the pose has drifted slightly off SO(3) due to floating-point error (e.g. after the chained matrix inversions/multiplications in hand-eye calibration's `draw_base_pose_on_image`).

### Removed

## 2026.5.0

### Breaking changes

### Added

### Changed
- Refactored `airo_camera_toolkit.cameras.multiprocess` to reduce code duplication. This should not have any impact on code using this module, as there are no breaking changes.
- Rewrote camera API to be more explicit about the difference between `get_*()` and`_retrieve_*` ([#187](https://github.com/airo-ugent/airo-mono/issues/187)). `get_*()` methods (e.g., `get_rgb_image()`) have been deprecated, instead, users must now explicitly call `grab_images()` and `retrieve_rgb_image()`. This reduces the chance of bugs occurring if a user of the camera toolkit doesn't know that `get_*()` waits for a new camera frame. Such bugs occurred commonly in user code, but also in the camera toolkit itself (see fixes below).
- Deprecated the previously-internal `_grab_images` and `_retrieve_*` names (and the Zed-specific `_retrieve_camera_pose` / `_request_spatial_map_update` / `_retrieve_spatial_map`). Calls still work via `@deprecated` compatibility wrappers.
- Calling any `retrieve_*` method before the first `grab_images()` now raises a uniform `RuntimeError` across all camera implementations.

### Fixed
- Fixed crash during camera calibration when the board was not fully visible ([#188](https://github.com/airo-ugent/airo-mono/issues/188)).
- Fixed `ImageConverter.image_in_opencv_format` mutating the internal float image buffer in place, which corrupted the values returned by subsequent calls to any of the `image_in_*` properties.
- Fixed `open3d_to_point_cloud` silently dropping custom attributes when converting back to a `PointCloud`.
- Fixed `"Haraud"` typo in `cv2_CALIBRATION_METHODS` (now `"Horaud"`), which propagated into result filenames and method-selection keys.
- Fixed `get_poses_of_aruco_markers` crashing with `AttributeError` when `cv2.aruco.estimatePoseSingleMarkers` returns exactly one of `rvecs`/`tvecs` as `None` (the guard used `and` instead of `or`).
- Fixed frame desync in `MultiprocessZedPublisher`: the left RGB and depth maps were read via the high-level `get_*` methods, which call `_grab_images()` again and so returned data from a different ZED capture than the right RGB and the recorded frame metadata.
- Fixed a similar frame desync in `MultiprocessRGBDRerunLogger`.
- Fixed `MultiprocessZedPublisher._write_spatial_map` crashing when the spatial map's full point cloud has no colors (`colors is None`); the buffer is now zero-filled in that case, mirroring the per-frame point-cloud handling.

### Removed
- Removed a stray `print(point)` left inside `ComposedTransform.transform_point`. This should have no functional impact.

## 2026.1.0

### Breaking changes
- Code implementation for communicating with Schunk grippers has been changed to `SchunkGripperProcess`, `SchunkEGK40_USB` has been relegated to the schunk branch of this repo.
- Default manipulator specs in `URrtde` class were wrong, they are now multiplied by π -> **caution**: your robot may suddenly move 3x faster if you didn't set joint speed yourself.
- Old airo-teleop package was removed from the monorepo, in favor of a new [airo-teleop](https://github.com/airo-ugent/airo-teleop/), which is now considered a sister repository.
- Changed the usage interface of the parameter constants in `zed.py`. These constants are now accessible through their respective dataclass (e.g., NEURAL_DEPTH_MODE -> InitParams.NEURAL_DEPTH_MODE).

### Added
- Added `gc_disabled()` context manager to temporarily disable garbage collection for performance-critical sections.
- Added `get_model()` method to `URrtde` to automatically detect the UR model (UR3, UR3e, UR5e)
- Added `_retrieve_camera_pose()` method to the `Zed` class in `zed.py` to retrieve the pose matrix of the camera.
- Added `_request_spatial_map_update` and `_retrieve_spatial_map` methods to the `Zed` class in `zed.py` to respectively request and retrieve a spatial map update using VSLAM.
- Added dataclasses for the different kinds of Zed parameters (init parameters, positional tracking and spatial mapping) and a `ZedSpatialMap` dataclass.
- Added extra test code in the `__main__` block of `zed.py` to test the new methods.
- Added a new file `multiprocess_zed_camera.py`, implementing ZED-specific publisher and receiver classes that extend the StereoRGBD publisher and receiver with tracking and spatial mapping data exchange over shared memory.

### Changed
- Improved `execute_trajectory` reliability: we now temporarily disable the garbage collector in the hot loop to reduce latency using `gc_disabled()`.
- Deprecated `AsyncExecutor`. It is a very thin wrapper around [`ThreadPoolExecutor(max_workers=1)`](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.Executor), which should be used instead.
- `get_model()` (see Added) is now used in the URrtde constructor to automatically detect the UR model and set the manipulator specs appropriately.
- Dropped support for Python 3.9 and added support for 3.12. This only has an impact on our CI workflow and should not impact you directly, but it does mean that airo-mono could stop working without any warning on Python 3.9 in the future.
- Changed incorrect usages of the updated parameter constants in `zed.py` throughout the `airo-camera-toolkit` (see Breaking changes).

### Fixed
- Multiprocess cameras will now get an initial frame upon initialization using `_grab_images`, to avoid premature reads of invalid data (e.g., calling `intrinsics_matrix()` before `get_rgb_image_as_int()` - the latter triggers `_grab_images`).
- `MultiprocessRGBDPublisher` now correctly publishes the FPS.
- `MultiprocessStereoRGBDPublisher` now correctly publishes the FPS.

### Removed

## 2025.11.0

### Breaking changes

### Added
- Added an `enable_pointcloud` flag to `Realsense` (default: `True`). When set to `False`, the point cloud will not be computed.
- Added an `enable_pointcloud` flag to `Multiprocess*RGBD[Publisher|Receiver]` classes (default: `True`). When set to `False`, the point cloud will not be transmitted.

### Changed
- Added a `Realsense._retrieve_colored_point_cloud` implementation, avoiding the costly default implementation. This improves performance of point cloud retrieval with Realsense cameras.
- Replace `time.time_ns()` with `time.perf_counter_ns()` in `execute_trajectory` implementations, for higher resolution timing and avoiding timing mistakes.

### Fixed
- Fixed timestamp in `MultiprocessRGBPublisher` and `MultiprocessRGBDPublisher` to represent the time when frames are captured from the camera, rather than when the message is created. This allows accurate latency measurement between image acquisition and processing.
- Fixed `extract_depth_from_depthmap_heuristic` function crashing when extracting depth values for points near image edges. The mask window now correctly clips to image boundaries and pads with NaN values when needed [#163](https://github.com/airo-ugent/airo-mono/issues/163).
- Fixed conversions between Open3D point clouds and airo-mono PointCloud types. They are now correctly casting between uint8 and float32. (Open3D uses floating point values between 0 and 1, but we use unsigned bytes between 0 and 255.)

### Removed

## 2025.9.0

### Breaking changes
- The ZED confidence map now returns values between 0 and 1 instead of 100 to 0, to be consistent with the newly added confidence maps in airo-mono.
- Assertions have been replaced with proper error handling and exceptions in several places to improve robustness and provide clearer error messages. This may affect existing code that relies on assertions for error checking.

### Added
- Add generic support for depth confidence maps in `airo-camera-toolkit`. Confidence maps are single-channel float32 images with values between 0 and 1, where 0 means no confidence and 1 means full confidence. A type has been added to `airo-typing`: `NumpyConfidenceMapType`.
  - The `DepthCamera` class has the most basic implementation, which naively assumes that confidence is lower around edges in the depth image. It uses Canny edge detection to find edges in the depth image and creates a confidence map based on the distance to the nearest edge.
  - The `StereoRGBDCamera` class has a more advanced implementation, which uses the left and right RGB images to compute a confidence map based on the disparity map. It uses the OpenCV `StereoSGBM` algorithm to compute the disparity map and then computes the confidence map based on the disparity values.
  - The `Realsense` class has a similar implementation to `StereoRGBDCamera`, but it uses a disparity map computed from the infrared images instead of the RGB images (because the D435 does not have a stereo RGB setup).
  - The `Zed` class has a built-in confidence map that is provided by the ZED SDK.
- `execute_trajectory` methods for executing time-parameterized trajectories on single and dual arm set-ups [#150](https://github.com/airo-ugent/airo-mono/issues/150)
- Unit tests for `execute_trajectory` methods

### Changed
- When an `AwaitableAction` timeouts, it will now print the file and line where it was created, as well as the file and line where `wait()` was called. This can help with debugging timeout issues.

### Fixed

### Removed

## 2025.8.0

### Breaking changes

#### airo-tulip

- Update airo-tulip to version 0.4.0, which returns odometry to the standard drive encoder based method.

#### NumPy 2

airo-mono is finally upgrading to NumPy 2.0! This is a major change that may break compatibility with some packages that depend on NumPy. Please read the notes below carefully.
In particular, the ZED SDK has been updated to version 5.0, which requires CUDA 12.8 to be installed.
You will need to update your CUDA installation and upgrade your ZED SDK to version 5.0 to use the ZED camera with airo-mono.

This has implications for downstream packages (or your own code). If you depend on certain software that requires an older version of NumPy, you may need to either:

- update that software to a version that is compatible with NumPy 2.0, or
- stick with airo-mono version 2025.7.0 or earlier until the software you depend on is updated.

The following changes have been made to airo-mono to support NumPy 2.0:

- Update NumPy to version > 2.0, which may break compatibility with some packages that depend on NumPy.
    - This forces downstream code to be compatible with the latest NumPy version.
    - With this change, we also update the OpenCV version to 4.10, which is compatible with NumPy 2.0.
    - With this change, we also update the Rerun version to 0.23, which is compatible with NumPy 2.0.
    - With this change, we also update the ZED SDK to version 5.0, which is compatible with NumPy 2.0.
- Update ZED SDK to version 5.0, which changes the API for the ZED camera provided by `airo-camera-toolkit` in the `Zed` class.
    - This requires CUDA 12.8 to be installed.
    - Depth modes have been replaced: you can now choose between `Zed.NEURAL_LIGHT_DEPTH_MODE`, `Zed.NEURAL_DEPTH_MODE`, and `Zed.NEURAL_PLUS_DEPTH_MODE`.
    - This improves depth quality, especially when using the neural plus model.
    - This also improves depth performance, especially when using the neural light model.
    - For more information, see the [ZED SDK 5.0 blog post](https://www.stereolabs.com/en-be/blog/introducing-zed-sdk-50).

### Added

- Add documentation on how to include custom sensors for odometry.

### Changed

### Fixed

- The `KELORobile` `move_platform_to_pose` method now calls the correct `get_odometry` method, allowing custom odometry implementations.

### Removed

## 2025.7.0

### Breaking changes

### Added

### Changed
- Update airo-tulip to version 0.3.0 for better orientation estimation.
- Use [`airo-ipc`](https://github.com/airo-ugent/airo-ipc) for multiprocessing in `airo-camera-toolkit`.

### Fixed
- Fixed a bug when the KELO Robile platform was moving around multiples of 360 degrees, where the target angle would switch.
- Fixed a bug where the KELO Robile platform would refuse to move to a pose if delta angle was close to 0.

### Removed

## 2025.4.0

### Breaking changes
 - internal dependencies are now listed as regular dependencies in the `setup.py` file to overcome issues and make the installation process less complicated. This implies you need to install packages according to their dependencies and can no longer use the `external` tag as in `pip install airo-typing[external]`.
 see [issue #91](https://github.com/airo-ugent/airo-mono/issues/91) and
 [PR](https://github.com/airo-ugent/airo-mono/pull/108) for more details.
 - `PointCloud` dataclass replaces the `ColoredPointCloudType` to support point cloud attritubes

### Added
- add method `as_single_polygon` to combine disconnected parts of a binary mask into a single polygon to the `Mask` class, useful for data formats that only allow for a single polygon such as YOLO.
- `PointCloud` dataclass as the main data structure for point clouds in airo-mono
- Notebooks to get started with point clouds, checking performance and logging to rerun
- Functions to crop point clouds, filter points with a mask (e.g. low-confidence points), and transform point clouds
- Functions to convert from our numpy-based dataclass to and from open3d point clouds
- `BoundingBox3DType`
- `Zed.ULTRA_DEPTH_MODE` to enable the ultra depth setting for the Zed cameras
- `OpenCVVideoCapture` implementation of `RGBCamera` for working with arbitrary cameras
- `MultiprocessRGBRerunLogger` and `MultiprocessRGBDRerunLogger` now allow you to pass an `entity_path` value which determines where the RGB and depth images will be logged
- `MobileRobot` and `KELORobile` interface and subclass added, to control mobile robots via the `airo-tulip` package
- drivers for a Schunk Gripper using a USB connection, might require additional work to make them more stable. Remko is the go-to person.
- airo-mono packages are now on PyPI 🎉

### Changed
- `coco-to-yolo` conversion now creates a single polygon of all disconnected parts of the mask instead of simply taking the first polygon of the list.
- Dropped support for python 3.8 and added 3.11 to the testing matrix [#103](https://github.com/airo-ugent/airo-mono/issues/103).
- Set python version to 3.10 because of an issue with the `ur_rtde` wheels [#121](https://github.com/airo-ugent/airo-mono/issues/121). Updated README.md to reflect this change.
- `URrtde` will now try connecting to do control interface up to 3 times before raising a `RuntimeError`.
- Renamed `Zed2i` to `Zed` and `zed2i.py` to `zed.py`, but kept the old names as aliases for backwards compatibility
- Locked `numpy` to versions `<2.0` for compatibility with `opencv`, since we are using a locked version of `opencv` that is not compatible with newer versions of `numpy`.

### Fixed
- Fixed bug in `get_colored_point_cloud()` that removed some points see issue [#25](https://github.com/airo-ugent/airo-mono/issues/25).
- Fixed bug requiring unplug-and-plug of USB cable for Realsense: see issue [#109](https://github.com/airo-ugent/airo-mono/issues/109).
- Fixed bug with Realsense cameras raising `RuntimeErrors` in RGB-depth alignment when CPU is busy. The camera will now try again once after 1 second.
- Removed camera imports in `airo_camera_toolkit.cameras`: see issue [#110](https://github.com/airo-ugent/airo-mono/issues/).
- Added `__init__.py` to `realsense` and `utils` in `airo_camera_toolkit.cameras`, fixing installs with pip and issue #113.
- Fixed bug that returned a transposed resolution in `MultiprocessRGBReceiver`.
- Using `Zed.PERFORMANCE_DEPTH_MODE` will now correctly use the performance mode instead of the quality mode.
- Shared memory files that were not properly cleaned up are now unlinked and then recreated.
- The wait interval for shared memory files has been reduced to .5 seconds (from 5), to speed up application start times.

### Removed
- `ColoredPointCloudType`

## 2024.1.0

### Breaking changes

### Added
- Calendar-based versioning scheme and introduction of accompanying changelog.

### Changed

### Fixed

### Removed
