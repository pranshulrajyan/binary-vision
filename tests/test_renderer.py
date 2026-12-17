import unittest
import re
import numpy as np

from renderer import render_frame


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class TestRenderer(unittest.TestCase):

    def setUp(self):
        self.frame = np.random.default_rng(42).integers(
            0, 256,
            size=(480, 640, 3),
            dtype=np.uint8
        )

    def test_all_rendering_modes(self):
        for mode in range(1, 7):
            with self.subTest(mode=mode):
                result = render_frame(self.frame, mode=mode)
                self.assertIsInstance(result, str)
                self.assertTrue(len(result) > 0)

    def test_binary_characters(self):
        result = strip_ansi(
            render_frame(self.frame, mode=1)
        )

        self.assertTrue(
            set(result) <= {"0", "1", "\n"}
        )

    def test_resolution(self):
        for width in [40, 100, 180, 300]:
            with self.subTest(width=width):
                result = strip_ansi(
                    render_frame(self.frame, width=width)
                )

                for row in result.splitlines():
                    self.assertEqual(len(row), width)

    def test_background_removal(self):
        mask = np.zeros((480, 640), dtype=np.uint8)

        result = strip_ansi(
            render_frame(self.frame, mask=mask)
        )

        self.assertEqual(result.strip(), "")

    def test_foreground_preservation(self):
        mask = np.full(
            (480, 640), 255, dtype=np.uint8
        )

        original = render_frame(self.frame)
        masked = render_frame(self.frame, mask=mask)

        self.assertEqual(original, masked)

    def test_black_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        result = strip_ansi(render_frame(frame))

        self.assertTrue(set(result) <= {"0", "\n"})

    def test_white_frame(self):
        frame = np.full(
            (480, 640, 3), 255, dtype=np.uint8
        )

        result = strip_ansi(render_frame(frame))

        self.assertTrue(set(result) <= {"1", "\n"})


if __name__ == "__main__":
    unittest.main()