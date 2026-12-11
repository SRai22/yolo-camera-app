"""Pure-torch YOLOX pre- and post-processing: letterbox, grid/stride decode and NMS.
No TensorRT, no HTTP: unit-testable on CPU. Input is a BGR frame; the model gets raw 0..255 values, as stock YOLOX expects."""
import functools
from dataclasses import dataclass
import numpy as np
import torch

STRIDES = (8, 16, 32)


# ---------------------------------------------------------------- geometry (two independent formulas, cross-checked by the tests)
def resize_pad_geometry(w, h, tw=640, th=640):
    """`resizeAndPadImage`: returns (new_w, new_h, top, bottom, left, right)."""
    aspect = w / h
    if w / tw > h / th:
        nw = tw; nh = int(nw / aspect)
    else:
        nh = th; nw = int(nh * aspect)
    top = max((th - nh) // 2, 0); bottom = max(th - nh - top, 0)
    left = max((tw - nw) // 2, 0); right = max(tw - nw - left, 0)
    return nw, nh, top, bottom, left, right


def calc_resize_pad(w, h, tw=640, th=640):
    """`calculateResizeAndPadding`: returns (resized_w, resized_h, left_pad, top_pad)."""
    aspect = w / h
    scale = tw / w if aspect > tw / th else th / h
    rw, rh = int(w * scale), int(h * scale)
    return rw, rh, (tw - rw) // 2, (th - rh) // 2


def _check_image(img):
    if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"expected HxWx3 BGR image, got shape {tuple(img.shape)}")


@functools.lru_cache(maxsize=32)
def _axis_weights(src, dst, device):
    """(dst x src) resampling matrix (cached per size/device; never mutate) matching OpenCV: INTER_AREA (exact fractional pixel-area weights) when shrinking
    an axis, bilinear (half-pixel) when enlarging it."""
    if dst <= src:
        scale = src / dst
        j = torch.arange(src, dtype=torch.float64)[None, :]
        lo = (torch.arange(dst, dtype=torch.float64) * scale)[:, None]
        hi = lo + scale
        wgt = (torch.minimum(j + 1, hi) - torch.maximum(j, lo)).clamp(min=0) / scale
    else:
        pos = ((torch.arange(dst, dtype=torch.float64) + 0.5) * src / dst - 0.5).clamp(min=0)
        i0 = pos.floor().long().clamp(max=src - 1)
        i1 = (i0 + 1).clamp(max=src - 1)
        f = pos - i0
        wgt = torch.zeros(dst, src, dtype=torch.float64)
        r = torch.arange(dst)
        wgt[r, i0] += 1 - f
        wgt[r, i1] += f
    return wgt.to(torch.float32).to(device)


def letterbox(img, tw=640, th=640):
    """HxWx3 (uint8/float, BGR) -> float32 (th,tw,3): aspect-preserving resize (OpenCV INTER_AREA semantics),
    centred, grey (114) padding, as in YOLOX training. uint8 input is rounded back to whole levels like cv2 does."""
    _check_image(img)
    h, w = img.shape[:2]
    nw, nh, top, _, left, _ = resize_pad_geometry(w, h, tw, th)
    x = img.to(torch.float32).permute(2, 0, 1)[None]
    if (nh, nw) != (h, w):
        if h % nh == 0 and w % nw == 0:                                       # integer ratio: area == plain average pooling
            x = torch.nn.functional.avg_pool2d(x, (h // nh, w // nw))
        else:
            x = torch.matmul(_axis_weights(h, nh, x.device), x)
            x = torch.matmul(x, _axis_weights(w, nw, x.device).T)
        if img.dtype == torch.uint8:
            x = x.round().clamp(0, 255)
    out = torch.full((1, 3, th, tw), 114.0, dtype=torch.float32, device=x.device)
    out[:, :, top:top + nh, left:left + nw] = x
    return out[0].permute(1, 2, 0).contiguous()


def preprocess(img, size=(640, 640)):
    """-> float32 [1,3,th,tw] ready for the engine: the letterboxed BGR frame as raw 0..255 values, channel first."""
    _check_image(img)
    tw, th = size
    return letterbox(img, tw, th).permute(2, 0, 1)[None].contiguous()


# ---------------------------------------------------------------- decode
@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    class_id: int
    confidence: float
    box_confidence: float


def decode(raw, img_w, img_h, tw=640, th=640, box_conf=0.5, class_conf=0.4):
    """raw [1,N,5+C] or [N,5+C] -> list[Box] in original-frame pixels."""
    if raw.ndim == 3:
        if raw.shape[0] != 1:
            raise ValueError("batch size must be 1")
        raw = raw[0]
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"bad output shape {tuple(raw.shape)}")
    n_expected = sum((th // s) * (tw // s) for s in STRIDES)
    if raw.shape[0] != n_expected:
        raise ValueError(f"expected {n_expected} anchors for {tw}x{th}, got {raw.shape[0]}")
    raw = raw.detach().to("cpu", torch.float32).numpy()       # one copy; the rest is cheap numpy (no per-op GPU launch cost)
    nc = raw.shape[1] - 5
    rw, rh, left_pad, top_pad = calc_resize_pad(img_w, img_h, tw, th)
    f32 = np.float32
    x_scale = f32(img_w) / f32(rw) if rw else f32(1)
    y_scale = f32(img_h) / f32(rh) if rh else f32(1)
    bt, ct = f32(box_conf), f32(class_conf)
    boxes, off = [], 0
    for s in STRIDES:
        gh, gw = th // s, tw // s
        blk = raw[off:off + gh * gw]; off += gh * gw
        sel = np.nonzero(blk[:, 4] >= bt)[0]
        if sel.size == 0:
            continue
        rows = blk[sel]
        cls = rows[:, 5:]
        cid = cls.argmax(1)                                       # first max on ties
        conf = cls[np.arange(len(sel)), cid]
        k = conf >= ct
        sel, rows, conf, cid = sel[k], rows[k], conf[k], cid[k]
        if sel.size == 0:
            continue
        gy, gx = (sel // gw).astype(np.float32), (sel % gw).astype(np.float32)
        sx, sy = f32(s) * x_scale, f32(s) * y_scale
        cx = ((rows[:, 0] + gx) * sx).astype(np.int32)
        cy = ((rows[:, 1] + gy) * sy).astype(np.int32)
        w = np.minimum(np.exp(rows[:, 2]) * sx, f32(1e9)).astype(np.int32)
        h = np.minimum(np.exp(rows[:, 3]) * sy, f32(1e9)).astype(np.int32)
        x, y = cx - w // 2, cy - h // 2
        xs = (x.astype(np.float32) - f32(left_pad) * x_scale).astype(np.int64)       # int - float32, truncated toward zero
        ys = (y.astype(np.float32) - f32(top_pad) * y_scale).astype(np.int64)
        xs, ys = np.maximum(xs, 0), np.maximum(ys, 0)
        ws, hs = np.minimum(w.astype(np.int64), img_w - xs), np.minimum(h.astype(np.int64), img_h - ys)
        obj = rows[:, 4]
        for i in range(len(xs)):
            boxes.append(Box(int(xs[i]), int(ys[i]), int(ws[i]), int(hs[i]), int(cid[i]), float(conf[i]), float(obj[i])))
    return boxes


# ---------------------------------------------------------------- NMS
def iou_int(a, b):
    ix0, iy0 = max(a.x, b.x), max(a.y, b.y)
    ix1, iy1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    if ix1 < ix0 or iy1 < iy0:
        return 0.0
    union = a.w * a.h + b.w * b.h - (ix1 - ix0) * (iy1 - iy0)
    if union == 0:
        return 0.0
    return float(np.float32((ix1 - ix0) * (iy1 - iy0)) / np.float32(union))


def nms(boxes, iou_threshold=0.5, check_class_id=False):
    """Greedy: sort by confidence desc, keep best, drop later boxes with IoU > threshold (class-agnostic by default)."""
    order = sorted(boxes, key=lambda b: -b.confidence)
    n = len(order)
    if n == 0:
        return []
    x = np.array([b.x for b in order], np.int64); y = np.array([b.y for b in order], np.int64)
    w = np.array([b.w for b in order], np.int64); h = np.array([b.h for b in order], np.int64)
    c = np.array([b.class_id for b in order])
    thr = np.float32(iou_threshold)
    merged = np.zeros(n, bool)
    keep = []
    for i in range(n):
        if merged[i]:
            continue
        keep.append(order[i])
        j = np.arange(i + 1, n)
        j = j[~merged[j]]
        if check_class_id:
            j = j[c[j] == c[i]]
        if j.size == 0:
            continue
        ix0, iy0 = np.maximum(x[i], x[j]), np.maximum(y[i], y[j])
        ix1, iy1 = np.minimum(x[i] + w[i], x[j] + w[j]), np.minimum(y[i] + h[i], y[j] + h[j])
        valid = (ix1 >= ix0) & (iy1 >= iy0)
        inter = np.where(valid, (ix1 - ix0) * (iy1 - iy0), 0)
        union = w[i] * h[i] + w[j] * h[j] - inter
        iou = np.where(valid & (union != 0), inter.astype(np.float32) / np.maximum(union, 1).astype(np.float32), np.float32(0))
        merged[j[iou > thr]] = True
    return keep
