"""Contour weight must respect both polarities and all shared layers."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from koicut.converters import artcontour
from koicut.converters.base import Draft


class ContourTests(unittest.TestCase):
    def scene(self, negative=False):
        self.rgb = np.full((128, 144, 3), 215, np.uint8)
        self.rgb[:, 60:64] = 25
        self.priority = np.zeros((128, 144), np.uint8)
        self.priority[:, 62:] = 127
        marks = np.zeros_like(self.priority, dtype=bool)
        marks[10:-10, 61] = True
        if negative:
            self.rgb = 255-self.rgb
        self.options = SimpleNamespace(art_mode="mixed", stroke=0, denoise=2)
        self.draft = Draft(technique="negative" if negative else "positive", lines=marks,
                           masks={"a": ~marks if negative else marks.copy()})

    def run_refine(self, accents=None):
        return artcontour.refine(self.rgb, self.draft, self.priority, accents, self.options)

    def test_only_existing_pigment_in_both_polarities(self):
        for negative in (False, True):
            self.scene(negative)
            before = self.draft.lines.copy()
            count = self.run_refine()
            self.assertGreater(count, 50)
            self.assertEqual((before ^ self.draft.lines).sum(), count)
            self.assertFalse(self.draft.lines[:, :60].any())
            self.assertFalse(self.draft.lines[:, 63:].any())
            np.testing.assert_array_equal(self.draft.masks["a"], self.draft.lines ^ negative)

    def test_protected_regions_and_choices(self):
        self.scene()
        self.assertEqual(self.run_refine(np.full_like(self.priority, 127)), 0)
        for attr, value in (("art_mode", "beta1"), ("art_mode", "background"),
                            ("stroke", 1), ("denoise", 1)):
            self.scene()
            setattr(self.options, attr, value)
            self.assertEqual(self.run_refine(), 0)
        self.scene()
        self.priority[:] = 127
        self.assertEqual(self.run_refine(), 0)
        self.scene()
        self.rgb[:] = 25
        self.assertEqual(self.run_refine(), 0)

    def test_cuts_deferred_and_narrow_channels_survive(self):
        self.scene()
        self.draft.technique = "hybrid"
        self.draft.cuts = np.zeros_like(self.draft.lines)
        self.draft.cuts[:37, 62] = True
        self.draft.deferred = np.zeros_like(self.draft.lines)
        self.draft.deferred[40:63, 60:63] = True
        self.draft.masks["b"] = self.draft.lines.copy()
        self.draft.masks["b"][80:110, 63] = True
        self.assertGreater(self.run_refine(), 0)
        self.assertFalse(self.draft.lines[:37, 62].any())
        self.assertFalse(self.draft.lines[40:63, 62].any())
        self.assertFalse(self.draft.lines[80:110, 62].any())
        self.assertEqual(cv2.connectedComponents(self.draft.masks["b"].view(np.uint8),
                                                 connectivity=4)[0], 3)
