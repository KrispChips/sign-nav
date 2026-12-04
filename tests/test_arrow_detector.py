"""arrows.ArrowDetector's pre/post-processing equals sign-sim's reference (train/arrow_detector.py
letterbox() / decode()), so the ONNX model sees exactly what it was checked with. No model
needed; skipped when sign-sim isn't checked out beside this repo."""
import importlib.util
import os

import numpy as np
import pytest

from signnav.arrows import ArrowDetector

REF = os.path.join(os.path.dirname(__file__), "..", "..", "sign-sim", "train", "arrow_detector.py")


@pytest.fixture(scope="module")
def ref():
    if not os.path.exists(REF):
        pytest.skip("sign-sim not checked out beside sign-nav")
    spec = importlib.util.spec_from_file_location("signsim_arrow_detector", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detector(size=640, conf=0.25, iou=0.5):
    d = object.__new__(ArrowDetector)                 # no ONNX file needed for these checks
    d.size, d.pad, d.min_score, d.nms_iou = size, 114, conf, iou
    return d


@pytest.mark.parametrize("h,w", [(57, 85), (130, 187), (301, 674), (754, 793), (193, 1683), (1200, 300)])
def test_letterbox_matches_reference(ref, h, w):
    rgb = np.random.default_rng(h * w).integers(0, 255, (h, w, 3), dtype=np.uint8)
    ours, s, pad = detector().letterbox(rgb)
    want, s2, pad2 = ref.letterbox(rgb, 640)
    assert ours.shape == (1, 3, 640, 640) and ours.dtype == np.float32
    assert s == s2 and tuple(pad) == tuple(pad2) and np.array_equal(ours, want)


def test_decode_matches_reference(ref):
    rng = np.random.default_rng(1)
    n = 8400
    out = np.zeros((1, 5, n), np.float32)
    out[0, 0] = rng.uniform(0, 640, n)
    out[0, 1] = rng.uniform(0, 640, n)
    out[0, 2:4] = rng.uniform(4, 80, (2, n))
    out[0, 4] = rng.uniform(0, 0.4, n)
    out[0, 4, :20] = rng.uniform(0.5, 0.99, 20)      # a few strong boxes, some overlapping
    out[0, :4, 10:20] = out[0, :4, 0:10] + 2
    ours = detector().decode(out, 0.5, (0, 140))
    want = ref.decode(out, 0.5, (0, 140), 0.25, 0.5)
    assert len(ours) == len(want) > 0
    assert np.allclose(np.array(ours), np.array(want))
    # boxes come back in crop pixels: undo the pad, then the scale
    cx, cy, w, h = out[0, :4, int(np.argmax(out[0, 4]))]
    x0, y0 = (cx - w / 2) / 0.5, (cy - h / 2 - 140) / 0.5
    assert np.allclose(ours[0][:2], (x0, y0), atol=1e-3)
