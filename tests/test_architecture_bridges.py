"""Only reinforce observed, unprotected short gaps in retained paper."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from koicut.converters import bridges, Draft


def count(mask):
    return cv2.connectedComponents(mask.view(np.uint8), connectivity=4)[0]-1


def render(mask, gray, negative=False, cuts=None, deferred=None, **settings):
    flags = dict(repair=True, trace_limit=10, denoise=2, stroke=0, bias=0)
    flags.update(settings)
    if cuts is None:
        cuts = np.zeros_like(mask)
    draft = Draft(technique="negative" if negative else "hybrid",
                  lines=cuts.copy() if negative else mask.copy(),
                  cuts=None if negative else cuts.copy(), deferred=deferred,
                  masks={"均衡": mask.copy(), "自定义": mask.copy()})
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    bridges.refine(rgb, draft, SimpleNamespace(**flags))
    np.testing.assert_array_equal(rgb[:, :, 0], gray)
    np.testing.assert_array_equal(draft.lines, cuts if negative else mask)
    if not negative:
        np.testing.assert_array_equal(draft.cuts, cuts)
    np.testing.assert_array_equal(draft.masks["均衡"], draft.masks["自定义"])
    out = draft.masks["均衡"]
    np.testing.assert_array_equal(out[mask], True)
    return out


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((112, 96), bool)
        self.m[18:94, 16:46] = True
        self.m[18:94, 49:79] = True
        self.gray = np.where(self.m, 35, 220).astype(np.uint8)
        self.gray[32:34, 46:49] = 39

    def test_only_one_supported_connection_in_either_axis(self):
        self.gray[64:66, 46:49] = 39
        for m, g in ((self.m, self.gray), (self.m.T.copy(), self.gray.T.copy())):
            result = render(m, g)
            self.assertEqual(count(m), 2)
            self.assertEqual(count(result), 1)
            self.assertEqual(count(~result), 1)
            self.assertEqual(np.count_nonzero(result ^ m), 6)
            self.assertTrue((g[result ^ m] == 39).all())

    def test_cuts_and_deferred_paths_remain_intact(self):
        block = np.zeros_like(self.m)
        block[33, 47] = True
        for kwargs in (dict(cuts=block), dict(cuts=block, negative=True), dict(deferred=block)):
            np.testing.assert_array_equal(render(self.m, self.gray, **kwargs), self.m)

    def test_preserve_existing_slots_and_border_to_border_channels(self):
        for mode in ("joined", "border", "third"):
            m = self.m.copy()
            if mode == "joined":
                m[90:93, 46:49] = True
            elif mode == "border":
                m[18:94, :16] = True
                m[18:94, 79:] = True
            else:
                m[31, 47] = True
            np.testing.assert_array_equal(render(m, self.gray), m)

    def test_short_span_opt_out_and_missing_evidence(self):
        for flags in (dict(trace_limit=0), dict(trace_limit=2), dict(repair=False),
                      dict(stroke=-1), dict(stroke=1), dict(denoise=1)):
            np.testing.assert_array_equal(render(self.m, self.gray, **flags), self.m)
        self.gray[:, 46:49] = 210
        np.testing.assert_array_equal(render(self.m, self.gray), self.m)
        self.gray.fill(45)
        np.testing.assert_array_equal(render(self.m, self.gray), self.m)

    def test_no_connection_to_small_flecks(self):
        self.m[:, 49:] = False
        self.m[30:38, 49:57] = True
        np.testing.assert_array_equal(render(self.m, self.gray), self.m)

    def test_diagonal_contact_already_bounds_white_channel(self):
        self.m[84, 46:48] = True
        self.m[85, 48] = True
        self.assertEqual(count(self.m), 2)
        np.testing.assert_array_equal(render(self.m, self.gray), self.m)

    def test_positive_and_negative_layers_keep_ownership(self):
        for technique in ("positive", "negative"):
            lines = self.m.copy() if technique == "positive" else np.zeros_like(self.m)
            draft = Draft(technique=technique, lines=lines.copy(),
                          masks={"均衡": self.m.copy(), "自定义": np.zeros_like(self.m)})
            options = SimpleNamespace(repair=True, trace_limit=3, stroke=0, denoise=3, bias=9)
            bridges.refine(np.repeat(self.gray[:, :, None], 3, axis=2), draft, options)
            np.testing.assert_array_equal(draft.lines, lines)
            self.assertEqual(count(draft.masks["均衡"]), 1)
            self.assertFalse(draft.masks["自定义"].any())
