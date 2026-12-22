"""Image geometry helpers for drone-image comparison."""

import cv2


def resize_images(before, after):
    """Fit AFTER inside BEFORE's canvas without stretching its aspect ratio.

    Any unused canvas area is filled by extending the nearest image edge.
    This keeps both arrays the same size for pixel-wise comparison.
    """
    if before is None or after is None:
        raise ValueError("Both images must be provided.")
    if before.ndim not in (2, 3) or after.ndim not in (2, 3):
        raise ValueError("Images must be two- or three-dimensional arrays.")
    if before.size == 0 or after.size == 0:
        raise ValueError("Images must not be empty.")

    target_height, target_width = before.shape[:2]
    source_height, source_width = after.shape[:2]
    if target_height <= 0 or target_width <= 0:
        raise ValueError("BEFORE image dimensions must be positive.")

    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, min(target_width, round(source_width * scale)))
    resized_height = max(1, min(target_height, round(source_height * scale)))

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(after, (resized_width, resized_height),
                          interpolation=interpolation)

    top = (target_height - resized_height) // 2
    bottom = target_height - resized_height - top
    left = (target_width - resized_width) // 2
    right = target_width - resized_width - left

    fitted = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REPLICATE
    )
    return before, fitted
