# Multiprocessing in the airo-camera-toolkit

Multiprocessing in the airo-camera-toolkit was born from a simple need:

> We want to command robots and at the same time view a smooth camera feed.

There a few things that make this difficult:
* Robot commands can take long to execute (several seconds)
* Robot commands need to be responsive and high frequency (e.g. 500 Hz)
* Retrieving images is quite slow (a few milliseconds) at high resolutions or when using depth
* Images need to be retrieved from several camera's
* We also might want to log, visualize, save images or videos.
* Parallellism in a [single Python process is tricky due to the GIL](https://stackoverflow.com/questions/18114285/what-are-the-differences-between-the-threading-and-multiprocessing-modules).

To overcome these difficulties we use [Zenoh](https://zenoh.io/) to create a solution where:
* Camera images can be retrieved, visualized, recorded, etc. without being blocked by user code (e.g. robot commands)
* Robot commands can be sent at high frequency without having to retrieve images inbetween

## Implementation
Two classes are at the core of our solution:
* `MultiprocessRGBPublisher`: publishes images from a camera over Zenoh, from its own process.
* `MultiprocessRGBReceiver`: receives these images and hides this complexity from its users.

The publisher is a `multiprocessing.Process`, so it publishes uninterrupted.
The receiver is an `RGBCamera`, so it follows the interface of a regular airo-camera-toolkit camera.
Depth, stereo and Zed variants exist for both.

## Usage
See the main function in [multiprocess_rgb_camera.py](./multiprocess_rgb_camera.py) for an example with a ZED camera.
Instead of instantiating a `Zed`, create a `MultiprocessRGBPublisher` with the camera class and its kwargs, and then one or more `MultiprocessRGBReceiver`s.
Like a regular `RGBCamera`, a receiver blocks in `grab_images()` until a new image is available.

Start publishers with the `spawn` start method (`multiprocessing.set_start_method("spawn")`): Zenoh, CUDA and ZED cameras do not survive a `fork`.

Always stop a receiver with `receiver.stop()`, or use it as a context manager.
Otherwise the Zenoh threads keep the interpreter from exiting.

```python
with MultiprocessRGBReceiver("camera") as receiver:
    receiver.grab_images()
    image = receiver.retrieve_rgb_image()
```

The arrays a receiver returns are read-only views into the received frame; call `.copy()` to modify one.

## Key expressions
Everything a publisher sends lives below its `namespace`, so `<namespace>/**` selects one camera.
Use a different namespace for each camera: a publisher warns when another one is alive on its namespace.

| Key expression | Content |
|----------------|---------|
| `<namespace>/frame` | the frames |
| `<namespace>/metadata` | answers queries with the resolution, fps and frame layouts |
| `<namespace>/alive` | liveliness token, present while the publisher runs |
| `<namespace>/pointcloud`, `<namespace>/spatial_map` | optional side streams |

Side streams are published separately, so receivers that do not need them (e.g. `enable_pointcloud=False`) never receive their bytes.
A receiver created with options its publisher does not support raises a `ValueError` when it is constructed.

## Surviving a publisher restart
`grab_images()` raises a `TimeoutError` when no new frame arrives within the receiver's `timeout` (30 s by default).
Call `reconnect()` to connect to the restarted publisher, which may use another resolution:

```python
try:
    receiver.grab_images()
except TimeoutError:
    receiver.reconnect()
    receiver.grab_images()
```

## Networking
By default, Zenoh stays on the local host, so two machines that use the same namespace do not receive each other's frames.
To communicate across machines, run a [Zenoh router](https://zenoh.io/docs/getting-started/deployment/) (`zenohd`) and pass the same `ZenohOptions` to the publisher and the receivers:

```python
from airo_camera_toolkit.cameras.multiprocess.zenoh_session import ZenohOptions

options = ZenohOptions(router_endpoint="tcp/192.168.0.10:7447")  # the host running zenohd
publisher = MultiprocessRGBPublisher(Zed, zenoh_options=options)
receiver = MultiprocessRGBReceiver("camera", zenoh_options=options)
```

Frames travel over the network then (~1.2 GB/s for FullHD RGBD at 60 FPS), and shared memory only helps peers on the same host.

## Shared memory
Zenoh's shared memory (SHM) transport roughly halves the latency of FullHD RGBD frames, but is opt-in: it locks its frame pool in memory, which is limited by `ulimit -l`.
This limit is often only 8 MB, while a FullHD RGBD pool needs about 140 MB.
Raise it once in `/etc/security/limits.d/` (requires logging in again):

```
<user>   soft   memlock   unlimited
<user>   hard   memlock   unlimited
```

Then pass `ZenohOptions(shm=True)` to the publisher and the receivers:

```python
options = ZenohOptions(shm=True)
publisher = MultiprocessRGBPublisher(Zed, zenoh_options=options)
receiver = MultiprocessRGBReceiver("camera", zenoh_options=options)
```

If the pool cannot be allocated, `ZenohWriter` raises a `RuntimeError` that explains the limit.
Receivers still copy each frame once when they read it.

Frames are published with `CongestionControl.DROP`, so a slow receiver never blocks the publisher.
With SHM, a frame is dropped, and a warning is logged, when all pool buffers are in use.
Without SHM, dropped frames are not logged.

You can measure the latency on your machine with `benchmarks/benchmark_multiprocess_rgbd_latency.py` (`--shm`, `--camera zed`).

## Additional features
Logging and recording images and videos is computationally expensive.
This can interfere with robot controllers.
For this reason we provide two additional classes that can be used to log and record images and videos in parallel and in separate processes.
All they need is the `namespace` of the publisher, and its `zenoh_options` if it does not use the defaults.

### Rerun Loggers
The `MultiprocessRGBRerunLogger` logs RGB images to Rerun from its own process.
First start a `MultiprocessRGBPublisher` and then a Rerun viewer from a termimal:
```bash
python -m rerun --memory-limit 8GB
```
Finally create a `MultiprocessRGBRerunLogger` with the namespace of the publisher, as in the main function of [mutliprocess_rerun_logger.py](./multiprocess_rerun_logger.py).

A RGBD variant of this class is also available.

### Video Recording
To enable video recording install FFMPEG 6.0 and the python package [ffmpegcv](https://github.com/chenxinfeng4/ffmpegcv), this can be done via conda:

```yaml
dependencies:
  - ffmpeg=6.0.0
  - x265 # not 100% if this need to be installed separately
  - pip
  pip:
    - ffmpegcv
```
To start recording RGB videos from a `MultiprocessRGBPublisher` create a `MultiprocessRGBVideoRecorder` with the namespace of the publisher, and start it, as in the main function of [multiprocess_video_recorder.py](./multiprocess_video_recorder.py).
Note that realtime video-encoding is computationally expensive, recording at 30 fps on laptops is not always possible.
The video recorder will try to keep up with the framerate, but will drop frames if it can't.
