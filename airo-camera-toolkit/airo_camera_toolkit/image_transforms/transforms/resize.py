import cv2
import numpy as np
from airo_camera_toolkit.image_transforms.image_transform import (
    HWCImageType,
    ImagePointType,
    ImageShapeType,
    ImageTransform,
)
from PIL import Image


class _ResizeBase(ImageTransform):
    """Shared geometry of the resize transforms. Subclasses only implement `transform_image`."""

    def __init__(self, input_shape: ImageShapeType, h: int, w: int, round_transformed_points: bool = True):
        """Create a new resize transform.

        Note: Transforming a point to or from a resized image can lead to non-integer coordinates. Pixel coordinates
            are however often expected to be integers, e.g. by the OpenCV draw functions. So by default, this class
            will round transformed points to the nearest integer. If you want to avoid the errors introduced by
            rounding, you can set `round_transformed_points` to False to get the exact transformed points as floats.

        Args:
            input_shape: Shape of the images that will be resized.
            h: Height of the resized image.
            w: Width of the resized image.
            round_transformed_points: Whether to round transformed points to the nearest integer.
        """
        super().__init__(input_shape)
        self.h = h
        self.w = w
        self.round_transformed_points = round_transformed_points

    @property
    def shape(self) -> ImageShapeType:
        if len(self._input_shape) == 2:
            return self.h, self.w

        c = self._input_shape[2]
        return self.h, self.w, c

    def transform_point(self, point: ImagePointType) -> ImagePointType:
        x, y = point
        if not (x >= 0 and x < self._input_w):
            raise ValueError(f"x-coordinate {x} is outside of the input image range [0, {self._input_w})")
        if not (y >= 0 and y < self._input_h):
            raise ValueError(f"y-coordinate {y} is outside of the input image range [0, {self._input_h})")

        w_scale = self.w / self._input_w
        h_scale = self.h / self._input_h

        x_float = w_scale * x
        y_float = h_scale * y

        if self.round_transformed_points:
            return round(x_float), round(y_float)

        return x_float, y_float

    def reverse_transform_point(self, point: ImagePointType) -> ImagePointType:
        x, y = point
        if not (x >= 0 and x < self.w):
            raise ValueError(f"x-coordinate {x} is outside of the resized image range [0, {self.w})")
        if not (y >= 0 and y < self.h):
            raise ValueError(f"y-coordinate {y} is outside of the resized image range [0, {self.h})")
        w_scale_inverse = self._input_w / self.w
        h_scale_inverse = self._input_h / self.h

        x_float = w_scale_inverse * x
        y_float = h_scale_inverse * y

        if self.round_transformed_points:
            return round(x_float), round(y_float)

        return x_float, y_float


class Resize(_ResizeBase):
    """Resize an image with Pillow's bicubic interpolation.

    This matches the resizing in `airo-dataset-tools` and gives better quality than OpenCV when downscaling, but it
    is roughly 10x slower (FullHD to 320x240). For real-time visualization, use `FastResize`.

    `uint8` images are resized directly. Other dtypes (e.g. `float32` or `uint16` depth maps) are resized per channel
    in float32 and cast back to the input dtype. Pillow clips bicubic overshoot for `uint8` only, so float results
    can lie slightly outside the input range.
    """

    def transform_image(self, image: HWCImageType) -> HWCImageType:
        size = (self.w, self.h)
        if image.dtype == np.uint8 and image.shape[-1] != 1:
            return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BICUBIC))

        channels = [image] if image.ndim == 2 else [image[..., c] for c in range(image.shape[2])]
        resized = [
            np.asarray(Image.fromarray(channel.astype(np.float32), mode="F").resize(size, Image.Resampling.BICUBIC))
            for channel in channels
        ]
        result = resized[0] if image.ndim == 2 else np.stack(resized, axis=-1)
        if np.issubdtype(image.dtype, np.integer):
            info = np.iinfo(image.dtype)
            result = np.clip(np.rint(result), info.min, info.max)
        return result.astype(image.dtype).reshape(self.shape)


class FastResize(_ResizeBase):
    """Resize an image with OpenCV's bilinear interpolation.

    This is at least 10x faster than `Resize` (FullHD to 320x240), at the cost of lower quality when downscaling.
    Use it for real-time visualization, and use `Resize` when the output feeds a model or a dataset.
    """

    def transform_image(self, image: HWCImageType) -> HWCImageType:
        return cv2.resize(image, (self.w, self.h)).reshape(self.shape)  # cv2 drops a trailing channel axis of size 1
