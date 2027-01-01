"""Synthetic and offline tests for distant people. No reference photographs."""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from koicut.converters import bodies, crowd, subject
from koicut.progress import Cancelled, reporting


class BodyDetectionTests(unittest.TestCase):
    def test_bundled_weights_and_checksum_failure(self):
        bodies.self_test()
        with patch.object(bodies, "MODEL_SHA256", "wrong"):
            self.assertEqual(bodies.locate(np.zeros((160, 200, 3), np.uint8)), ())

    def test_overview_and_local_views_cover_edges_and_limit_work(self):
        for w, h in ((920, 570), (500, 500), (1300, 244), (360, 920), (220, 250)):
            seen = np.zeros((h, w), np.uint8)
            full, *tiles = bodies._views(w, h)
            self.assertEqual(full, (0, 0, w, h))
            self.assertLessEqual(len(tiles), 4)
            for x, y, width, height in tiles:
                seen[y:y+height, x:x+width] += 1
            if tiles:
                self.assertTrue(seen.all())
                self.assertGreater(seen.max(), 1)

    def test_output_heads_can_arrive_in_different_orders(self):
        classes = [np.zeros((1, n*n, 80), np.float32) for n in (52, 26, 13)]
        boxes = [np.zeros((1, n*n, 32), np.float32) for n in (52, 26, 13)]
        classes[0][0, 52*9+14, 0] = .85
        classes[0][0, 55, [0, 4]] = [.32, .75]
        _, transform = bodies._input(np.zeros((208, 416, 3), np.uint8))
        expected = list(bodies._decode(classes+boxes, transform))
        self.assertEqual(len(expected), 1)
        self.assertAlmostEqual(expected[0][0], 87.5)
        self.assertAlmostEqual(expected[0][1], -56.5)
        self.assertEqual(expected, list(bodies._decode((boxes+classes)[::-1], transform)))
        with self.assertRaises(ValueError):
            list(bodies._decode(boxes, transform))

    def test_corrupt_inference_keeps_existing_path(self):
        net = Mock()
        net.forward.return_value = [np.array([np.nan])]
        with patch.object(bodies, "_detector", return_value=net):
            self.assertEqual(bodies.locate(np.zeros((200, 400, 3), np.uint8)), ())


class DistantGroupTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((400, 640, 3), 216, np.uint8)
        self.field = np.zeros((400, 640), np.float32)
        self.people = [bodies.Body((x, y, 26, 88), .72) for x, y in
                       [(0, 124), (240, 257), (614, 64)]]
        for member in self.people:
            x, y, w, h = member.box
            self.rgb[y:y+h, x+4:x+w-4] = 30
        self.detect = self.enterContext(patch.object(bodies, "locate", return_value=self.people))

    @staticmethod
    def predict(crop):
        return cv2.resize(np.float32(crop[:, :, 0] < 100), (192, 192))

    def test_different_rows_and_both_edges_without_face_or_row_proposals(self):
        before = self.rgb.copy()
        extra = crowd.supplement(self.rgb, None, self.field, self.predict)
        for f in self.people:
            x, y, w, h = f.box
            self.assertGreater(extra[y+h//2, x+w//2], .8)
        self.assertFalse(extra[:, 64:201].any())
        np.testing.assert_array_equal(before, self.rgb)

    def test_one_detection_or_gallery_behind_main_person_is_insufficient(self):
        self.assertEqual(crowd._group(self.people[:1], 400, 640), ())
        close = bodies.Body((100, 30, 120, 300), .87)
        self.assertEqual(crowd._group([close, *self.people], 400, 640), ())
        weak = bodies.Body((100, 14, 20, 84), .27)
        self.assertEqual(crowd._group([weak, self.people[0]], 400, 640), ())

    def test_recognised_bodies_are_not_reprocessed(self):
        predict = Mock(side_effect=self.predict)
        self.field[124:212, :26] = 1.
        self.field[257:345, 240:266] = 1.
        before = self.field.copy()
        extra = crowd.supplement(self.rgb, self.field, self.field, predict)
        self.assertEqual(predict.call_count, 1)
        self.assertGreater(extra[100, 627], .8)
        self.assertFalse(extra[:, :300].any())
        np.testing.assert_array_equal(before, self.field)

    def test_failure_to_confirm_and_absent_person_do_not_crop(self):
        for invalid in (None, np.full((192, 192), np.nan), np.zeros((192, 192))):
            self.assertIsNone(crowd.supplement(self.rgb, None, self.field, Mock(return_value=invalid)))
        self.rgb[:230] = 216
        self.assertIsNone(crowd.supplement(self.rgb, None, self.field, self.predict))

    def test_unrelated_neighbour_in_crop_is_not_an_extra_person(self):
        self.rgb[266:336, 270:284] = 0
        rect, matte = crowd._person(self.rgb, self.people[1], self.predict)
        result = self.field.copy()
        result[rect] = matte
        self.assertGreater(result[300, 252], .9)
        self.assertFalse(result[300, 270:].any())

    def test_dense_group_needs_overview_support_and_preserves_rear_region(self):
        front = [bodies.Body((85+25*i, 282, 17, 50), .74) for i in range(14)]
        self.detect.return_value = front
        self.assertIsNone(crowd._cluster(self.rgb, self.field, front))
        self.field[131:306, 135:343] = .59
        self.rgb.fill(210)
        for member in front:
            x, y, w, h = member.box
            self.rgb[y:y+h, x:x+w] = 30
        matte = crowd.supplement(self.rgb, None, self.field, self.predict)
        self.assertGreater(matte[160, 211], .8)
        self.assertGreater(matte[301, 240], .8)
        self.assertFalse(matte[:20].any())
        self.assertTrue(np.all((matte >= 0) & (matte <= 1)))

    def test_small_image_and_well_supported_matte_skip_the_detector(self):
        self.assertIsNone(crowd.supplement(self.rgb[:128], None, self.field[:128], self.predict))
        with patch.object(subject, "_confidence", return_value=np.ones((192, 192), np.float32)):
            subject.group_foreground(self.rgb, self.field)
        self.detect.assert_not_called()

    def test_cancellable_during_local_refinement(self):
        def stop(*_):
            raise Cancelled()
        with reporting(stop), self.assertRaises(Cancelled):
            crowd.supplement(self.rgb, None, self.field, self.predict)

    def test_truncated_crowd_cannot_replace_missing_overview(self):
        self.detect.return_value = [
            bodies.Body((x, y, 11, 33), .68)
            for x in range(20, 600, 24) for y in (50, 204)]
        self.field[45:188, 10:610] = .28
        predictor = Mock()
        self.assertIsNone(crowd.supplement(self.rgb, None, self.field, predictor))
        predictor.assert_not_called()

    def test_many_tiny_separate_subjects_do_not_require_a_solid_band(self):
        self.detect.return_value = [bodies.Body((x, 124, 9, 28), .72)
                                    for x in range(70, 570, 96)]
        self.rgb.fill(218)
        for member in self.detect.return_value:
            x, y, w, h = member.box
            self.rgb[y:y+h, x:x+w] = 30
        result = crowd.supplement(self.rgb, None, self.field, self.predict)
        self.assertGreater(result[130, 73], .8)
        self.assertFalse(result[:, 95:150].any())

    def test_coherent_second_row_recovers_smaller_people(self):
        self.field[124:212, :26] = 1.
        self.field[257:345, 240:266] = 1.
        for x in (80, 164, 390):
            self.people.append(bodies.Body((x, 131, 10, 32), .72))
            self.rgb[131:163, x:x+10] = 34
        result = crowd.supplement(self.rgb, self.field, self.field, self.predict)
        for x in (80, 164, 390):
            self.assertGreater(result[142, x+5], .8)
