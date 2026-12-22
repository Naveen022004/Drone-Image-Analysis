import unittest

import numpy as np

from image_geometry import resize_images


class ResizeImagesTests(unittest.TestCase):
    def test_output_matches_before_canvas_without_stretching(self):
        before = np.zeros((100, 200, 3), dtype=np.uint8)
        after = np.zeros((200, 100, 3), dtype=np.uint8)
        after[:, :50] = (0, 0, 255)
        after[:, 50:] = (0, 255, 0)

        returned_before, fitted = resize_images(before, after)

        self.assertIs(returned_before, before)
        self.assertEqual(fitted.shape, before.shape)
        # A portrait image fitted into a landscape canvas retains a
        # centered 50x100 content area rather than being stretched wide.
        self.assertTrue(np.all(np.any(fitted[0:100, 75:125] != 0, axis=2)))
        self.assertTrue(np.array_equal(fitted[:, :74], np.repeat(
            fitted[:, 74:75], 74, axis=1
        )))

    def test_same_aspect_ratio_fills_canvas(self):
        before = np.zeros((80, 120, 3), dtype=np.uint8)
        after = np.full((40, 60, 3), 127, dtype=np.uint8)

        _, fitted = resize_images(before, after)

        self.assertEqual(fitted.shape, before.shape)
        self.assertTrue(np.all(fitted == 127))

    def test_rejects_empty_images(self):
        before = np.zeros((0, 10, 3), dtype=np.uint8)
        after = np.zeros((10, 10, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            resize_images(before, after)


if __name__ == "__main__":
    unittest.main()
