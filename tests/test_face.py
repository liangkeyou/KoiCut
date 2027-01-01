"""Offline YuNet integration and source-grid positioning without personal images."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import face
from koicut.progress import Cancelled, reporting


class FaceTests(unittest.TestCase):
    def test_model_loads_from_unicode_path_and_accepts_both_input_sizes(self):
        data = face.MODEL.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), face.MODEL_SHA256)
        self.assertIn("MIT License", face.MODEL.with_name("YuNet-LICENSE.txt").read_text("utf8"))
        self.assertIn(face.MODEL_SHA256, face.MODEL.with_name("YuNet-SOURCE.txt").read_text("utf8"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"人像 定位.onnx"
            path.write_bytes(data)
            with patch.object(face, "MODEL", path):
                face.self_test()

    def test_missing_or_corrupt_weights_are_not_executed(self):
        image = np.zeros((200, 300, 3), np.uint8)
        with TemporaryDirectory() as tmp, patch.object(face.cv2, "FaceDetectorYN") as factory:
            path = Path(tmp)/"missing.onnx"
            with patch.object(face, "MODEL", path):
                self.assertIsNone(face.locate(image))
                path.write_bytes(b"git-lfs pointer or incomplete download")
                self.assertIsNone(face.locate(image))
                with self.assertRaises(OSError):
                    face.self_test()
            factory.create.assert_not_called()

    def test_position_and_order_on_source_grid(self):
        image = np.full((720, 1440, 3), (70, 130, 210), np.uint8)
        # 1440 x 720 -> 288 x 144, padded to 320 x 192 at (16, 24).
        raw = np.array([[36, 44, 120, 100, 65, 75, 125, 75, 95, 93,
                         75, 116, 115, 116, .91]], dtype=np.float32)
        with patch.object(face.cv2, "FaceDetectorYN") as factory:
            detector = factory.create.return_value
            detector.detect.side_effect = [(1, raw), (1, None)]
            result = face.locate(image)
            self.assertIsNotNone(result)
            first, second = [call.args[0] for call in detector.detect.call_args_list]
            self.assertEqual(first.shape, (192, 320, 3))
            self.assertEqual(second.shape, (352, 640, 3))
            self.assertFalse(first[:24].any())
            np.testing.assert_array_equal(first[24, 16], [210, 130, 70])
            np.testing.assert_array_equal(image[0, 0], [70, 130, 210])
        self.assertEqual(result.box, (100., 100., 600., 500.))
        self.assertAlmostEqual(result.score, .91)
        np.testing.assert_allclose(result.landmarks,
                                   [(245, 255), (545, 255), (395, 345), (295, 460), (495, 460)])

    def test_selection_by_centre_size_and_requested_subject(self):
        def at(x, y, size, score):
            return face.Face((x, y, size, size), np.zeros((5, 2), np.float32), score)
        middle = at(410, 210, 180, .95)
        duplicate = at(408, 208, 177, .82)
        outer = at(25, 260, 180, .95)
        small = at(780, 260, 50, .94)
        faces = [outer, small, duplicate, middle]
        self.assertIs(face._choose(faces, 1000, 600, None), middle)
        self.assertIs(face._choose(faces, 1000, 600, (.81, .47)), small)
        self.assertIs(face._choose(faces, 1000, 600, (.10, .54)), outer)
        self.assertIs(face._choose(faces, 1000, 600, (.496, .495)), middle)
        self.assertIs(face._choose([outer, at(480, 280, 40, .99)], 1000, 600, None), outer)

    def test_skip_padding_invalid_and_uncertain_detections(self):
        invalid = np.array([[0, 0, 5, 5, *([0]*10), .99],
                            [24, 60, 80, 50, *([45]*10), .30],
                            [24, 60, 80, 50, *([np.nan]*10), .95]], dtype=np.float32)
        with patch.object(face.cv2, "FaceDetectorYN") as factory:
            factory.create.return_value.detect.return_value = (1, invalid)
            self.assertIsNone(face.locate(np.zeros((90, 300, 3), np.uint8)))
            factory.create.side_effect = cv2.error("model unavailable")
            self.assertIsNone(face.locate(np.zeros((90, 300, 3), np.uint8)))

    def test_cancellation_is_not_treated_as_no_face(self):
        def cancel(*_):
            raise Cancelled()
        with patch.object(face.cv2, "FaceDetectorYN"), reporting(cancel):
            with self.assertRaises(Cancelled):
                face.locate(np.zeros((100, 150, 3), np.uint8))
