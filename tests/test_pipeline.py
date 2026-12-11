"""Pipeline unit tests: letterbox, preprocessing, decode and NMS.
Pure torch/numpy, no TensorRT. Runs inside the slim image (host torch is not usable): see tests/test_pipeline_docker.py.
Fixture /fixtures/letterbox.npz (made on the host with OpenCV by tests/test_pipeline_docker.py) enables the INTER_AREA parity test."""
import math, os, unittest
try:
    import numpy as np
    import torch

    from server import pipeline as P
    from server.detector import Detector
except Exception as _e:        # host Python has no usable torch/fastapi: these run inside the container images
    raise unittest.SkipTest(f"runs inside the container images ({_e.__class__.__name__})")

LABELS = ["person", "chair", "bench", "bed", "couch", "tv"]
N = 8400
OFF = {8: 0, 16: 6400, 32: 8000}   # first row of each stride block
GRID = {8: 80, 16: 40, 32: 20}


def raw_zeros():
    return torch.zeros(1, N, 11)


def put(raw, stride, gy, gx, tx=0., ty=0., tw=0., th=0., obj=0.9, cls=(0.8, 0, 0, 0, 0, 0)):
    row = OFF[stride] + gy * GRID[stride] + gx
    raw[0, row, :4] = torch.tensor([tx, ty, tw, th]); raw[0, row, 4] = obj; raw[0, row, 5:] = torch.tensor(cls, dtype=torch.float32)


class TestGeometry(unittest.TestCase):
    def test_resize_pad_known_sizes(self):
        self.assertEqual(P.resize_pad_geometry(1920, 1080), (640, 360, 140, 140, 0, 0))   # newW,newH,top,bottom,left,right
        self.assertEqual(P.resize_pad_geometry(1080, 1920), (360, 640, 0, 0, 140, 140))
        self.assertEqual(P.resize_pad_geometry(640, 640), (640, 640, 0, 0, 0, 0))
        self.assertEqual(P.resize_pad_geometry(320, 240), (640, 480, 80, 80, 0, 0))       # upscaling
        self.assertEqual(P.resize_pad_geometry(1000, 333), (640, 213, 213, 214, 0, 0))    # odd pad: remainder goes bottom

    def test_calc_resize_pad_known_sizes(self):
        self.assertEqual(P.calc_resize_pad(1920, 1080), (640, 360, 0, 140))               # resizedW,resizedH,leftPad,topPad
        self.assertEqual(P.calc_resize_pad(1080, 1920), (360, 640, 140, 0))
        self.assertEqual(P.calc_resize_pad(1280, 720), (640, 360, 0, 140))

    def test_padding_always_fills_target(self):
        for w in (160, 333, 640, 721, 1000, 1280, 1920):
            for h in (90, 333, 480, 640, 720, 1080):
                nw, nh, t, b, l, r = P.resize_pad_geometry(w, h)
                self.assertEqual((nw + l + r, nh + t + b), (640, 640), (w, h))
                self.assertTrue(min(t, b, l, r) >= 0 and nw <= 640 and nh <= 640)

    def test_the_two_formulas_differ_by_at_most_one_pixel(self):
        for w in range(300, 2000, 37):
            for h in range(200, 1200, 41):
                nw, nh, *_ = P.resize_pad_geometry(w, h); rw, rh, _, _ = P.calc_resize_pad(w, h)
                self.assertLessEqual(max(abs(nw - rw), abs(nh - rh)), 1, (w, h))


class TestLetterbox(unittest.TestCase):
    def test_shape_grey_padding_and_content(self):
        img = torch.full((360, 640, 3), 100, dtype=torch.uint8)
        out = P.letterbox(img)
        self.assertEqual(tuple(out.shape), (640, 640, 3))
        self.assertTrue(bool((out[:140] == 114).all()) and bool((out[500:] == 114).all()), "pad must be grey (114)")
        self.assertTrue(torch.allclose(out[140:500], torch.full((360, 640, 3), 100.)))

    def test_portrait_pads_left_right(self):
        out = P.letterbox(torch.full((640, 360, 3), 50, dtype=torch.uint8))
        self.assertTrue(bool((out[:, :140] == 114).all()) and bool((out[:, 500:] == 114).all()))

    @unittest.skipUnless(os.path.exists("/fixtures/letterbox.npz"), "needs OpenCV-made fixture")
    def test_matches_opencv_inter_area(self):
        fx = np.load("/fixtures/letterbox.npz")
        for name in fx.files:
            if not name.startswith("src_"):
                continue
            key = name[4:]
            out = P.letterbox(torch.from_numpy(fx[name])).numpy()
            diff = np.abs(out - fx["ref_" + key].astype(np.float32))
            tol_max = 1.0                                          # exact INTER_AREA: at most one grey level apart
            print(f"\n[letterbox vs cv2 INTER_AREA] {key}: max {diff.max():.2f} mean {diff.mean():.4f}")
            self.assertLessEqual(diff.max(), tol_max, key)


class TestWeightCache(unittest.TestCase):
    def test_axis_weights_cached_and_rows_sum_to_one(self):
        d = torch.device("cpu")
        a = P._axis_weights(1280, 640, d)
        self.assertIs(a, P._axis_weights(1280, 640, d))
        self.assertTrue(torch.allclose(a.sum(1), torch.ones(640), atol=1e-5))
        up = P._axis_weights(320, 640, d)
        self.assertTrue(torch.allclose(up.sum(1), torch.ones(640), atol=1e-5))

    def test_repeated_preprocess_is_identical(self):
        img = torch.randint(0, 256, (720, 1280, 3), dtype=torch.uint8)
        self.assertTrue(torch.equal(P.preprocess(img), P.preprocess(img)))


class TestPreprocess(unittest.TestCase):
    def const(self, b, g, r):
        img = torch.empty(640, 640, 3, dtype=torch.uint8); img[..., 0], img[..., 1], img[..., 2] = b, g, r
        return img

    def test_output_shape_dtype(self):
        out = P.preprocess(self.const(1, 2, 3))
        self.assertEqual((tuple(out.shape), out.dtype), ((1, 3, 640, 640), torch.float32))

    def test_values_are_raw_bgr_without_normalisation(self):
        o = P.preprocess(self.const(10, 20, 30))[0, :, 0, 0]
        self.assertEqual(o.tolist(), [10.0, 20.0, 30.0])       # channel order stays B, G, R

    def test_layout_indexes_pixels_correctly(self):
        ys, xs = torch.meshgrid(torch.arange(640), torch.arange(640), indexing="ij")
        img = torch.stack([ys % 256, xs % 256, (ys + xs) % 256], -1).to(torch.uint8)
        out = P.preprocess(img)
        y, x = 5, 7
        self.assertEqual(float(out[0, 0, y, x]), y % 256)
        self.assertEqual(float(out[0, 1, y, x]), x % 256)
        self.assertEqual(float(out[0, 2, y, x]), (y + x) % 256)

    def test_padding_is_grey(self):
        out = P.preprocess(torch.full((360, 640, 3), 255, dtype=torch.uint8))
        self.assertEqual(float(out[0, 0, 0, 0]), 114.0)         # top pad pixel
        self.assertEqual(float(out[0, 0, 320, 320]), 255.0)

    def test_accepts_float_input_and_rejects_bad_shapes(self):
        P.preprocess(torch.full((100, 200, 3), 7.0))
        for bad in (torch.zeros(100, 200), torch.zeros(100, 200, 4), torch.zeros(3, 100, 200), torch.zeros(0, 10, 3)):
            with self.assertRaises(ValueError):
                P.preprocess(bad)


class TestDecode(unittest.TestCase):
    def test_empty_output(self):
        self.assertEqual(P.decode(raw_zeros(), 640, 640), [])

    def test_stride8_anchor_on_square_frame(self):
        r = raw_zeros(); put(r, 8, 10, 20, tx=.5, ty=.25, cls=(0, .8, 0, 0, 0, 0))
        (b,) = P.decode(r, 640, 640)
        self.assertEqual((b.x, b.y, b.w, b.h, b.class_id), (160, 78, 8, 8, 1))   # cx=int(20.5*8)=164, cy=int(10.25*8)=82
        self.assertTrue(all(type(v) is int for v in (b.x, b.y, b.w, b.h, b.class_id)))

    def test_block_order_strides_16_and_32(self):
        r = raw_zeros(); put(r, 16, 3, 4); put(r, 32, 0, 0, tx=.5, ty=.5)
        got = {(b.x, b.y, b.w, b.h) for b in P.decode(r, 640, 640)}
        self.assertEqual(got, {(56, 40, 16, 16), (0, 0, 32, 32)})

    def test_confidence_is_class_score_only(self):
        r = raw_zeros(); put(r, 8, 1, 1, obj=.6, cls=(.5, 0, 0, 0, 0, 0))
        (b,) = P.decode(r, 640, 640)
        self.assertAlmostEqual(b.confidence, 0.5, places=6); self.assertAlmostEqual(b.box_confidence, 0.6, places=6)

    def test_thresholds_are_inclusive_and_independent(self):
        r = raw_zeros(); put(r, 8, 1, 1, obj=.5, cls=(.4, 0, 0, 0, 0, 0))                 # exactly at defaults: kept
        self.assertEqual(len(P.decode(r, 640, 640)), 1)
        r = raw_zeros(); put(r, 8, 1, 1, obj=.49, cls=(.9, 0, 0, 0, 0, 0))
        self.assertEqual(P.decode(r, 640, 640), [])                                         # objectness gate
        r = raw_zeros(); put(r, 8, 1, 1, obj=.9, cls=(.39, 0, 0, 0, 0, 0))
        self.assertEqual(P.decode(r, 640, 640), [])                                         # class gate
        self.assertEqual(len(P.decode(r, 640, 640, class_conf=0.3)), 1)
        r = raw_zeros(); put(r, 8, 1, 1, obj=.3, cls=(.9, 0, 0, 0, 0, 0))
        self.assertEqual(len(P.decode(r, 640, 640, box_conf=0.25)), 1)

    def test_argmax_ties_pick_first_class(self):
        r = raw_zeros(); put(r, 8, 1, 1, cls=(0, 0, .9, 0, .9, 0))
        self.assertEqual(P.decode(r, 640, 640)[0].class_id, 2)

    def test_letterbox_scaling_and_pad_removal_1080p(self):
        r = raw_zeros(); put(r, 8, 20, 30, tx=.5, ty=.5)                                      # scale 8*3=24
        (b,) = P.decode(r, 1920, 1080)
        self.assertEqual((b.x, b.y, b.w, b.h), (720, 480 - 420, 24, 24))                      # y minus int(140*3)

    def test_clamped_to_frame(self):
        r = raw_zeros(); put(r, 32, 0, 19, tx=.5, ty=.5, tw=1.0, th=1.0)
        (b,) = P.decode(r, 640, 640)
        w = int(np.float32(np.exp(np.float32(1.0))) * np.float32(32)); x = int(19.5 * 32) - w // 2
        self.assertEqual((b.x, b.w), (x, min(w, 640 - x)))
        r = raw_zeros(); put(r, 32, 0, 0, tx=0., ty=0., tw=2.0, th=2.0)                       # would start at negative x,y
        (b,) = P.decode(r, 640, 640)
        self.assertEqual((b.x, b.y), (0, 0))

    def test_accepts_2d_and_3d_rejects_bad_shapes(self):
        r = raw_zeros(); put(r, 8, 1, 1)
        self.assertEqual(len(P.decode(r[0], 640, 640)), 1)
        for bad in (torch.zeros(1, 100, 11), torch.zeros(2, N, 11), torch.zeros(1, N, 4), torch.zeros(N)):
            with self.assertRaises(ValueError):
                P.decode(bad, 640, 640)


def box(x, y, w, h, c=0, s=.9):
    return P.Box(x=x, y=y, w=w, h=h, class_id=c, confidence=s, box_confidence=1.0)


class TestNms(unittest.TestCase):
    def test_iou_values(self):
        self.assertAlmostEqual(P.iou_int(box(0, 0, 10, 10), box(0, 0, 10, 5)), 0.5)
        self.assertEqual(P.iou_int(box(0, 0, 10, 10), box(10, 0, 10, 10)), 0.0)          # touching edges
        self.assertEqual(P.iou_int(box(0, 0, 10, 10), box(50, 50, 5, 5)), 0.0)
        self.assertEqual(P.iou_int(box(0, 0, 0, 0), box(0, 0, 0, 0)), 0.0)                # zero area

    def test_threshold_is_strictly_greater(self):
        a, b = box(0, 0, 10, 10, s=.9), box(0, 0, 10, 5, s=.8)                           # IoU exactly 0.5
        self.assertEqual(len(P.nms([a, b], 0.5)), 2)
        self.assertEqual(len(P.nms([a, b], 0.49)), 1)

    def test_keeps_highest_score_and_does_not_modify_boxes(self):
        a, b = box(0, 0, 10, 10, s=.7), box(1, 1, 10, 10, s=.95)
        (k,) = P.nms([a, b], 0.5)
        self.assertEqual((k.x, k.y, k.w, k.h, k.confidence), (1, 1, 10, 10, .95))

    def test_default_is_class_agnostic(self):
        a, b = box(0, 0, 10, 10, c=0, s=.9), box(0, 0, 10, 10, c=1, s=.8)
        self.assertEqual([k.class_id for k in P.nms([a, b], 0.5)], [0])
        self.assertEqual(len(P.nms([a, b], 0.5, check_class_id=True)), 2)

    def test_output_sorted_by_score_desc(self):
        out = P.nms([box(0, 0, 5, 5, s=.5), box(100, 0, 5, 5, s=.9), box(200, 0, 5, 5, s=.7)], 0.5)
        self.assertEqual([k.confidence for k in out], [.9, .7, .5])

    def test_suppressed_box_does_not_suppress_others(self):
        a, b, c = box(0, 0, 10, 10, s=.9), box(6, 0, 10, 10, s=.8), box(12, 0, 10, 10, s=.7)
        out = P.nms([a, b, c], 0.2)                                                        # IoU(a,b)=IoU(b,c)=0.25, IoU(a,c)=0
        self.assertEqual([k.confidence for k in out], [.9, .7])

    def test_empty(self):
        self.assertEqual(P.nms([], 0.5), [])


class FakeEngine:
    input_shape = (1, 3, 640, 640)
    output_shape = (1, N, 11)
    def __init__(self, raw): self.raw, self.last = raw, None
    def infer(self, x): self.last = x; return self.raw


class TestDetector(unittest.TestCase):
    def test_wiring_labels_defaults_and_timings(self):
        r = raw_zeros(); put(r, 8, 20, 30, tx=.5, ty=.5, cls=(0, 0, 0, .9, 0, 0))
        eng = FakeEngine(r); det = Detector(eng, LABELS, device="cpu")
        res = det.detect(torch.zeros(1080, 1920, 3, dtype=torch.uint8))
        self.assertEqual(tuple(eng.last.shape), (1, 3, 640, 640))
        self.assertEqual([(d.label, d.class_id, d.x, d.y, d.w, d.h) for d in res.detections], [("bed", 3, 720, 60, 24, 24)])
        self.assertEqual((res.width, res.height), (1920, 1080))
        for k in ("preprocess_ms", "inference_ms", "postprocess_ms"):
            self.assertGreaterEqual(getattr(res, k), 0.0)

    def test_per_call_threshold_override_and_nms(self):
        r = raw_zeros(); put(r, 8, 5, 5, tw=1., th=1., obj=.3, cls=(.9, 0, 0, 0, 0, 0)); put(r, 8, 5, 6, tw=1., th=1., obj=.3, cls=(.8, 0, 0, 0, 0, 0))
        det = Detector(FakeEngine(r), LABELS, device="cpu")
        img = torch.zeros(640, 640, 3, dtype=torch.uint8)
        self.assertEqual(det.detect(img).detections, [])
        self.assertEqual(len(det.detect(img, box_conf=0.25, nms_iou=0.99).detections), 2)
        self.assertEqual(len(det.detect(img, box_conf=0.25, nms_iou=0.01).detections), 1)

    def test_label_count_must_match_model(self):
        with self.assertRaises(ValueError):
            Detector(FakeEngine(raw_zeros()), LABELS[:3], device="cpu")


if __name__ == "__main__":
    unittest.main()
