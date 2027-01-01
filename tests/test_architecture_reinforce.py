"""Width reinforcement must preserve open spaces, incisions and output layers."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from koicut.converters import Draft, reinforce


def pieces(m):
    return cv2.connectedComponents(m.view(np.uint8), connectivity=4)[0]-1


def run(mask, cuts=None, deferred=None, flat=False, **settings):
    params = dict(repair=True, trace_limit=10, stroke=0, denoise=2, bias=0)
    params.update(settings)
    rgb = np.full((*mask.shape, 3), 203, np.uint8)
    if not flat:
        rgb[mask] = 57
    draft = Draft(technique='hybrid', cuts=cuts, deferred=deferred, lines=mask.copy(),
                  masks={"均衡": mask.copy(), "自定义": mask.copy()})
    reinforce.refine(rgb, draft, SimpleNamespace(**params))
    np.testing.assert_array_equal(draft.lines, mask)
    np.testing.assert_array_equal(draft.masks["均衡"], draft.masks["自定义"])
    return draft.masks["均衡"]


class ReinforcementTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((144, 173), bool)
        self.mask[18:125, 61] = True
        self.mask[16:29, 52:72] = True
        self.mask[115:127, 52:72] = True

    def test_reinforce_horizontal_and_vertical_contacts(self):
        for original in (self.mask, self.mask.T.copy()):
            result = run(original)
            self.assertTrue(result[original].all())
            self.assertGreater(result.sum(), original.sum()+80)
            self.assertEqual(pieces(result), 1)
            self.assertEqual(pieces(~result), 1)

    def test_exclude_cuts_and_deferred_areas(self):
        cuts = np.zeros_like(self.mask)
        cuts[:, 60] = ~self.mask[:, 60]
        deferred = np.zeros_like(self.mask)
        deferred[:, 62] = ~self.mask[:, 62]
        result = run(self.mask, cuts, deferred)
        self.assertFalse(result[cuts | deferred].any())

    def test_preserve_open_channels_and_separate_pieces(self):
        m = self.mask
        m[31:130, 65] = True
        m[15:135, 85:95] = True
        m[50:75, 86:92] = False
        m[58, 86:90] = True
        m[65, 86:90] = True
        m[36:43, 115] = True
        result = run(m)
        self.assertEqual(pieces(m), pieces(result))
        self.assertEqual(pieces(~m), pieces(~result))
        self.assertFalse(result[40:100, 62:65].any())
        np.testing.assert_array_equal(result[:, 110:], m[:, 110:])

    def test_opt_out_and_no_source_contrast(self):
        for flags in (dict(flat=True), dict(repair=False), dict(trace_limit=0),
                      dict(denoise=1), dict(stroke=-1), dict(stroke=2)):
            np.testing.assert_array_equal(run(self.mask, **flags), self.mask)
