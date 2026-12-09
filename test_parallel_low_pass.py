import unittest

import numpy as np

from parallel_low_pass import benchmark, parallel_blur, sequential_blur


class BlurTests(unittest.TestCase):
    def test_parallel_matches_serial_for_color_and_grayscale(self):
        rng = np.random.default_rng(42)
        for shape in ((37, 29, 3), (37, 29)):
            image = rng.integers(0, 256, size=shape, dtype=np.uint8)
            expected = sequential_blur(image, kernel_size=7, sigma=1.5)
            actual = parallel_blur(
                image, workers=3, kernel_size=7, sigma=1.5
            )
            np.testing.assert_array_equal(actual, expected)

    def test_kernel_larger_than_partition_and_small_image(self):
        image = np.arange(8 * 5, dtype=np.uint8).reshape((8, 5))
        expected = sequential_blur(image, kernel_size=21, sigma=5)
        actual = parallel_blur(image, workers=4, kernel_size=21, sigma=5)
        np.testing.assert_array_equal(actual, expected)

    def test_single_worker_uses_serial_result(self):
        image = np.arange(15 * 9, dtype=np.uint8).reshape((15, 9))
        np.testing.assert_array_equal(
            parallel_blur(image, workers=1),
            sequential_blur(image),
        )

    def test_invalid_kernel_and_worker_count_are_rejected(self):
        image = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sequential_blur(image, kernel_size=2)
        with self.assertRaises(ValueError):
            parallel_blur(image, workers=0)

    def test_benchmark_reports_requested_worker_counts(self):
        image = np.zeros((12, 12), dtype=np.uint8)
        results = benchmark(image, worker_counts=(1, 2), repeats=1, kernel_size=3)
        self.assertEqual([result["workers"] for result in results], [1, 2])
        self.assertTrue(all(result["parallel_seconds"] > 0 for result in results))


if __name__ == "__main__":
    unittest.main()
