"""Add a separate scale view to GMCR results. No video decoding or calibration needed."""

import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

METHODS = ("legacy", "matched_band", "gmcr_kb")
INK = (54, 43, 28)
FONT = cv.FONT_HERSHEY_SIMPLEX


def ticks(span, count):
    """Readable 1/2/5 divisions. Keep the exact grid end, even for partial scans."""
    ideal = span / max(1, count)
    unit = 10 ** math.floor(math.log10(ideal))
    step = next(v * unit for v in (1, 2, 5, 10) if v * unit >= ideal)
    values = [0.0]
    for i in range(1, math.ceil(span / step)):
        if span - i * step >= 0.75 * step:
            values.append(i * step)
    return values + [span]


def with_axes(pan, mm_px, method):
    """x=0 at the left boundary. y=0 at the first row, increasing clockwise."""
    if method not in METHODS or not math.isfinite(mm_px) or mm_px <= 0:
        raise ValueError("请检查方法名和轴向尺度 mm_px")
    h, w = pan.shape[:2]
    span = w * mm_px
    # Legacy stores both ends of the seam. KB4 samples [0, 360) periodically.
    period = h - int(method == "legacy")
    fs = max(14, round(min(h * 0.034, max(w * 0.012, h * 0.021))))
    thick = max(1, round(fs / 12))
    scale = cv.getFontScaleFromHeight(FONT, fs, thick)

    def size(s):
        return cv.getTextSize(s, FONT, scale, thick)[0]

    def label(img, s, x, y):
        tw, th = size(s)
        cv.putText(
            img,
            s,
            (round(x - tw / 2), round(y + th / 2)),
            FONT,
            scale,
            INK,
            thick,
            cv.LINE_AA,
        )

    def rule(p, q):
        cv.line(out, p, q, INK, thick, cv.LINE_AA)

    xname = "Axial distance (mm)"
    yname = "Circumferential angle" if size("Circumferential angle")[0] < h else "Angle"
    top = max(2 * fs, (size(yname)[0] + 4 * fs - h) // 2)
    extra = max(0, (size(xname)[0] + 2 * fs - w) // 2)
    x0 = 8 * fs + extra
    y0 = top
    x1, y1 = x0 + w, y0 + h
    out = np.full((y1 + top + 5 * fs, x1 + 4 * fs + extra, 3), 255, np.uint8)
    gap = max(3, thick + 2)
    rule((x0 - gap, y0), (x0 - gap, y1 + gap))
    rule((x0 - gap, y1 + gap), (x1, y1 + gap))
    for deg in range(0, 361, 45 if h >= 18 * fs else 90):
        y = y0 + round(period * deg / 360)
        rule((x0 - fs, y), (x0 - gap, y))
        text = str(deg)
        tx = x0 - 2 * fs - size(text)[0] / 2
        label(out, text, tx, y)
        cv.circle(
            out,
            (x0 - round(1.63 * fs), y - round(0.37 * fs)),
            max(2, round(0.15 * fs)),
            INK,
            thick,
            cv.LINE_AA,
        )
    rail = np.full((3 * fs, h + 2 * top, 3), 255, np.uint8)
    label(rail, yname, rail.shape[1] / 2, 1.5 * fs)
    out[: rail.shape[1], extra : extra + 3 * fs] = cv.rotate(
        rail, cv.ROTATE_90_COUNTERCLOCKWISE
    )
    fmt = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
    spacing = max(7 * fs, size(fmt(span))[0] + 3 * fs)
    marks = ticks(span, min(16, w // spacing))
    for v in marks:
        x = x0 + round(v * w / span)
        rule((x, y1 + gap), (x, y1 + fs))
        tw = size(fmt(v))[0]
        if len(marks) == 2 and w < spacing:
            x += (-1 if v == 0 else 1) * (tw / 2 + fs / 2)
        label(out, fmt(v), x, y1 + round(2.25 * fs))
    label(out, xname, x0 + w / 2, y1 + round(4.85 * fs))
    # Copy last, preserving every original BGR pixel even at the border.
    out[y0:y1, x0:x1] = pan
    return out


def write_axes(dest, pan, mm_px, method):
    view = with_axes(pan, float(mm_px), method)
    ok, data = cv.imencode(".png", view)
    if not ok:
        raise IOError(dest)
    data.tofile(str(dest))


def annotate(root):
    """Accept a batch root, one run or one GMCR_Eval method folder."""
    total = 0
    for path in sorted(root.rglob("meta.json")):
        d = path.parent
        if d.name not in METHODS or not (d / "panorama.png").is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        if meta.get("method") != d.name:
            continue
        pan = cv.imdecode(np.fromfile(d / "panorama.png", np.uint8), cv.IMREAD_COLOR)
        if pan is None or pan.shape[:2] != (meta["width"], meta["output_width"]):
            raise ValueError(f"{d} 全景尺寸和元数据不一致")
        write_axes(d / "panorama_axes.png", pan, meta["mm_px"], d.name)
        total += 1
    for path in sorted(root.rglob("tube_check.json")):
        d = path.parent
        if (d / "legacy" / "meta.json").exists():
            continue
        info = json.loads(path.read_text(encoding="utf-8-sig"))
        for name in METHODS:
            src = d / (name + ".png")
            if not src.is_file():
                continue
            pan = cv.imdecode(np.fromfile(src, np.uint8), cv.IMREAD_COLOR)
            if pan is None or pan.shape[:2] != (
                info["W"],
                info["columns"] * info["frames"],
            ):
                raise ValueError(f"{src} 和 tube_check.json 尺寸不一致")
            write_axes(d / (name + "_axes.png"), pan, info["delta_mm"], name)
            total += 1
    if not total:
        raise ValueError("未找到 GMCR 结果，请指定包含原始全景和对应 JSON 的目录")
    print(f"已更新 {total} 张坐标图，原图保持不变。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="GMCR results directory")
    annotate(parser.parse_args().results)
