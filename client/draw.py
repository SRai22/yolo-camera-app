"""Draws detection boxes + labels on a BGR frame (used by the browser stream)."""
import cv2

_PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241), (182, 89, 155), (156, 188, 26),
            (34, 126, 230), (166, 166, 127)]


def color_for(class_id):
    return _PALETTE[class_id % len(_PALETTE)]


def label_text(det):
    return f"{det['label']} {int(round(det['confidence'] * 100))}%"


def draw_detections(img, detections, copy=True):
    out = img.copy() if copy else img
    H, W = out.shape[:2]
    for d in detections:
        x0, y0 = max(0, d["x"]), max(0, d["y"])
        x1, y1 = min(W - 1, d["x"] + d["w"]), min(H - 1, d["y"] + d["h"])
        if x1 <= x0 or y1 <= y0:
            continue
        col = color_for(d["class_id"])
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        text = label_text(d)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y0 - 4 if y0 - th - base - 4 >= 0 else y0 + th + 4              # above the box, or inside it at the top edge
        by0 = ty - th - base // 2 - 2
        cv2.rectangle(out, (x0, max(0, by0)), (min(W - 1, x0 + tw + 4), min(H - 1, ty + base)), col, -1)
        cv2.putText(out, text, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
