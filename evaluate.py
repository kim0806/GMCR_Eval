"""Ruler diagnostics. Source pulses identify landmarks, only output pixels supply measured distances."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.signal import find_peaks

from pipeline import dump, save, table
from ruler_auto import detect


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stats(a):
    if not len(a):
        return dict(n=0, mae=None, rmse=None, p95=None, max=None)
    a = np.abs(a)
    return dict(
        n=len(a),
        mae=float(a.mean()),
        rmse=float(np.sqrt(np.mean(a * a))),
        p95=float(np.percentile(a, 95)),
        max=float(a.max()),
    )


def measures(points, length, delta):
    # Real IDs, never difference adjacent detections with unknown IDs or cross an interruption.
    def dist(i, j):
        if i in points and j in points and points[i][1] == points[j][1]:
            return float((points[j][0] - points[i][0]) * delta)

    d = dist(0, length)
    results = dict(
        length_mm=d,
        signed_mm=None if d is None else d - length,
        abs_mm=None if d is None else abs(d - length),
        relative_pct=None if d is None else abs(d - length) / length * 100,
    )
    pairs = []
    for step in (1, 10):
        e = []
        for start in range(0, length - step + 1, step):
            value = dist(start, start + step)
            if value is not None:
                e.append(value - step)
                pairs.append(
                    dict(
                        start_mm=start,
                        end_mm=start + step,
                        pitch_mm=step,
                        measured_mm=value,
                        error_mm=value - step,
                    )
                )
        results[str(step) + "mm"] = dict(stats(e), available=length // step)
    drift = []
    for i in sorted(points):
        loc = dist(0, i)
        drift.append(
            dict(
                id_mm=i,
                x_px=points[i][0],
                segment=points[i][1],
                z_mm=loc,
                error_mm=None if loc is None else loc - i,
            )
        )
    results["drift_mm"] = stats(
        [q["error_mm"] for q in drift if q["id_mm"] and q["error_mm"] is not None]
    )
    return results, pairs, drift


def sector(g, bounds, theta, roll):
    m = g.shape[0]
    idx = np.arange(
        int(round(m * (bounds[0] - theta))), int(round(m * (bounds[1] - theta)))
    )
    return g[(idx[:, None] + roll) % m, np.arange(g.shape[1])].mean(axis=0)


def subpixel(profile, k):
    if k <= 0 or k >= len(profile) - 1:
        return float(k)
    a, b, c = profile[k - 1 : k + 2]
    den = a - 2 * b + c
    return float(k + np.clip((a - c) / (2 * den), -0.5, 0.5)) if den < 0 else float(k)


def automatic(g, rows, cfg, meta, roll, seg, out, diagnostic=None):
    ev = cfg["eval"]
    step, L = ev["major_mm"], ev["length_mm"]
    src = np.array([float(r["slit_gray"]) for r in rows])
    keys = np.array([i for i, r in enumerate(rows) if r["x"] != ""])
    pos = np.array([int(rows[i]["x"]) for i in keys])
    majors = find_peaks(
        src, prominence=ev["min_prominence"], distance=ev.get("source_min_gap", 3)
    )[0]
    long = sector(g, ev["long_sector"], cfg["theta_start_turn"], roll)
    fine = sector(g, ev["fine_sector"], cfg["theta_start_turn"], roll)
    check = sector(
        g, ev.get("cross_sector", [0.482, 0.512]), cfg["theta_start_turn"], roll
    )
    peaks = find_peaks(long, prominence=ev["min_prominence"] * 0.65, distance=2)[0]
    table(
        out / "source_peaks.csv",
        [dict(frame=rows[k]["frame"], gray=src[k]) for k in majors],
        ["frame", "gray"],
    )
    if diagnostic is None:
        diagnostic = {}
    diagnostic["source_count"] = len(majors)
    mode = ev.get("ruler_mode", "auto")
    if mode not in ("auto", "dual", "legacy"):
        raise ValueError("ruler_mode 应为 auto、dual 或 legacy")
    if (
        mode != "legacy"
        and meta.get("method") in ("gmcr_kb", "legacy", "matched_band")
        and meta["segments"] == 1
        and not roll.any()
        and (seg == 0).all()
    ):
        result, info = detect(g, meta["mm_px"], ev)
        diagnostic.update(info)
        if result is not None:
            pts, traces = result
            left, right = info["roi_px"]
            table(
                out / "profiles.csv",
                [
                    dict(x=i, major=v[0], major_b=v[1], fine=v[2], cross_check=v[3])
                    for i, v in enumerate(zip(*traces), left)
                ],
            )
            notes = [
                "Dual-band panorama IDs. Verify endpoints and major ticks in ticks_overlay.png.",
                f"Source candidates: {len(majors)}. Paired panorama ticks: {info['major_count']}.",
            ]
            if info["unpaired_major_mm"]:
                notes.append(
                    f"Unpaired major ticks excluded (mm): {info['unpaired_major_mm']}"
                )
            if info["unresolved_start_mm"]:
                notes.append(
                    "Only observed fine intervals reported; see ruler_detection.json."
                )
            return pts, notes
        if (
            mode == "dual"
            or "roi" in ev
            or "bands" in ev
            or info.get("paired_candidates", 0)
        ):
            table(
                out / "profiles.csv",
                [
                    dict(x=i, major=a, fine=b, cross_check=c)
                    for i, (a, b, c) in enumerate(zip(long, fine, check))
                ],
            )
            return {}, [
                info["reason"],
                "Review the ROI, or use --ticks for observed landmarks.",
            ]
    diagnostic["method"] = "legacy_profiles"
    table(
        out / "profiles.csv",
        [
            dict(x=i, major=a, fine=b, cross_check=c)
            for i, (a, b, c) in enumerate(zip(long, fine, check))
        ],
    )
    notes = []
    points = {}
    expected = L // step + 1
    source_reliable = (
        len(majors) == expected
        and np.max(np.abs(np.diff(majors) / np.median(np.diff(majors)) - 1)) <= 0.48
    )
    if (
        not source_reliable
        and ev.get("allow_panorama_anchors", False)
        and len(peaks) == expected
        and meta["segments"] == 1
    ):
        # At 30 fps a narrow bright mark can pass between samples at a fixed radius.
        # Only use existing image peaks. Do not space them uniformly or infer missing ones.
        notes.append(
            "Provisional panorama-only IDs. Check both endpoints and all 5 mm labels manually."
        )
        points = {
            j * step: (subpixel(long, int(q)), int(seg[q])) for j, q in enumerate(peaks)
        }
    else:
        if len(majors) != L // step + 1:
            return points, [
                f"Source major count {len(majors)} != {L // step + 1}. Check source_peaks.csv or use manual landmarks."
            ]
        if np.max(np.abs(np.diff(majors) / np.median(np.diff(majors)) - 1)) > 0.48:
            return points, ["Ambiguous source landmark spacing. Review manually."]
        if not len(peaks):
            return points, ["No panorama peaks."]
        # Obtain approximate column from image provenance. No use of nominal speed or true total length.
        used = set()
        for j, k in enumerate(majors):
            loc = np.interp(subpixel(src, k), keys, pos)
            near = np.argmin(abs(keys - k))
            sg = int(rows[keys[near]]["segment"])
            left, right = (
                np.searchsorted(keys, k),
                np.searchsorted(keys, k, side="right"),
            )
            if (
                left == right
                and 0 < left < len(keys)
                and int(rows[keys[left - 1]]["segment"])
                != int(rows[keys[left]]["segment"])
            ):
                continue
            candidates = [
                int(q)
                for q in peaks
                if seg[q] == sg and abs(q - loc) < max(3, 1.8 / meta["mm_px"])
            ]
            if not candidates:
                continue
            q = min(candidates, key=lambda q: abs(q - loc))
            if q in used:
                continue
            used.add(q)
            points[j * step] = (subpixel(long, q), sg)

    # Require exactly four independent fine peaks between adjacent 5-mm anchors.
    # A second angular sector rejects isolated noise and compressed-video artifacts.
    def fine_peaks(profile):
        return find_peaks(
            profile,
            prominence=ev["fine_prominence"],
            distance=max(1, round(0.39 / meta["mm_px"])),
        )[0]

    f1, f2 = fine_peaks(fine), fine_peaks(check)
    for j in range(0, L, step):
        if j not in points or j + step not in points:
            continue
        (a, u), (b, v) = points[j], points[j + step]
        if u != v or b <= a:
            continue
        guard = max(0.8, 0.38 * (b - a) / step)
        p, q = [f[(f > a + guard) & (f < b - guard)] for f in (f1, f2)]
        if (
            len(p) != step - 1
            or len(q) != step - 1
            or np.max(abs(p - q)) > max(1, 0.42 * (b - a) / step)
        ):
            continue
        for i, k in enumerate(p, 1):
            points[j + i] = (subpixel(fine, k), u)
    if len(points) < L + 1:
        notes.append(
            "Only resolved intervals reported. Do not infer missing 1 mm lines from larger divisions."
        )
    return points, notes


def plots(out, rows, drift, length):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5.4), layout="constrained")
    a, b = fig.subplots(2)
    a.plot(
        [int(r["frame"]) for r in rows], [float(r["total_ms"]) for r in rows], lw=0.9
    )
    a.set(ylabel="Reconstruction (ms)", xlabel="Frame (first run)")
    for r in rows:
        if r["reset"] == "1":
            a.axvline(int(r["frame"]), color="red", alpha=0.4)
    z = np.full(length + 1, np.nan)
    for q in drift:
        if q["error_mm"] is not None:
            z[q["id_mm"]] = q["error_mm"]
    b.axhline(0, color="gray", lw=1)
    b.plot(z, ".", ms=3, color="tab:blue")
    b.plot(np.arange(0, length + 1, 10), z[::10], "o-", lw=1, ms=3, color="teal")
    b.set(ylabel="Drift (mm)", xlabel="Reference position (mm)", xlim=(-2, length + 2))
    if np.isnan(z).all():
        b.text(0.5, 0.8, "No verified origin", transform=b.transAxes, ha="center")
    fig.savefig(out / "drift_curve.pdf")


def evaluate(out, manual=None, repeat_count=None, overrides=None):
    for label in [manual]:
        if (
            label
            and Path(label).resolve().parent == out.resolve()
            and Path(label).name
            in {
                "ticks_auto.csv",
                "pair_review_template.csv",
                "ticks.csv",
                "profiles.csv",
                "source_peaks.csv",
                "intervals.csv",
                "extra_peaks_review.csv",
            }
        ):
            raise ValueError(
                "Copy the CSV under a new name before editing, e.g. manual.csv"
            )
    cfg, meta = [
        json.loads((out / f).read_text(encoding="utf8"))
        for f in ("config.json", "meta.json")
    ]
    if overrides:
        cfg["eval"].update(overrides)
    rows = read(out / "offsets.csv")
    img = cv.imdecode(np.fromfile(out / "panorama.png", np.uint8), cv.IMREAD_COLOR)
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    if g.shape != (meta["width"], meta.get("output_width", g.shape[1])):
        raise ValueError("全景尺寸不匹配，必须使用原始 panorama.png")
    if not np.isfinite(meta["mm_px"]) or meta["mm_px"] <= 0:
        raise ValueError("meta.json 中的 mm_px 不合法")
    roll = np.zeros(g.shape[1], int)
    seg = np.full_like(roll, -1)
    for r in read(out / "ownership.csv"):
        sl = slice(int(r["begin"]), int(r["end"]))
        roll[sl] = int(r["roll"])
        seg[sl] = int(r["segment"])
    ev = cfg["eval"]
    L = ev["length_mm"]
    if L < 10 or ev["major_mm"] < 2 or L % ev["major_mm"] or L < ev["major_mm"]:
        raise ValueError("请检查刻度长度和主刻度间隔")
    diag = {}
    pts, notes = automatic(g, rows, cfg, meta, roll, seg, out, diag)
    dual = diag.get("accepted", False)
    diag["manual_override"] = bool(manual)
    diag["eval_config"] = ev
    dump(out / "ruler_detection.json", diag)
    if dual:
        print(
            f"  自动定位刻尺（双侧） 主线 {diag['major_count']} 条，"
            f"原始候选 {diag['source_count']}，请复核 ticks_overlay.png"
        )
    elif not manual and not pts:
        print("  未确认刻度编号，需复核。", *notes)
    cols = ["id_mm", "x_px", "segment"]
    table(
        out / "ticks_auto.csv",
        [
            dict(id_mm=i, x_px=pts.get(i, ("", ""))[0], segment=pts.get(i, ("", ""))[1])
            for i in range(L + 1)
        ],
        cols,
    )
    if manual:
        pts = {}
        for r in read(manual):
            if not r["x_px"].strip():
                continue
            i, x = int(r["id_mm"]), float(r["x_px"])
            if (
                i in pts
                or not 0 <= i <= L
                or not 0 <= x <= len(seg) - 1
                or seg[round(x)] < 0
            ):
                raise ValueError(f"Invalid or repeated tick {i}")
            pts[i] = x, int(seg[round(x)])
        notes = ["Manual labels replace automatic positions."]
    if any(pts[i][0] >= pts[j][0] for i, j in zip(sorted(pts), sorted(pts)[1:])):
        if manual:
            raise ValueError("Tick IDs must increase with x")
        pts = {}
        notes.append("Non-monotone automatic IDs. Use manual landmarks.")
    measures_out, pairs, drift = measures(pts, L, meta["mm_px"])
    if meta["segments"] > 1:
        notes.append(
            "Grey separators are non-measurable. Cross-segment distances excluded."
        )
    if repeat_count is not None and repeat_count < 0:
        raise ValueError("repeat-count must be >= 0")
    measures_out.update(
        annotation="manual" if manual else "auto_review_required",
        detection="manual" if manual else diag["method"],
        notes=notes,
        calibration=meta["scale_status"],
        measurable=measures_out["length_mm"] is not None,
        repeat_count=repeat_count,
        repeat_pct=None if repeat_count is None else 100 * repeat_count / (L + 1),
        pair_review=None,
    )
    dump(out / "accuracy.json", measures_out)
    table(out / "ticks.csv", drift, cols + ["z_mm", "error_mm"])
    table(
        out / "intervals.csv",
        pairs,
        ["start_mm", "end_mm", "pitch_mm", "measured_mm", "error_mm"],
    )
    # Additional peaks are flags for manual duplicate checks, never automatic ground truth.
    long = sector(g, ev["long_sector"], cfg["theta_start_turn"], roll)
    if dual:
        from scipy.ndimage import gaussian_filter1d

        mid, span = diag["bands_center_width"][0]
        trace = sector(g, [mid - span / 2, mid + span / 2], 0, roll)
        long = gaussian_filter1d(trace, max(0.4, 0.17 / meta["mm_px"]))
    extra = []
    for k in find_peaks(long, prominence=ev["min_prominence"] * 0.65, distance=2)[0]:
        if seg[k] < 0:
            continue
        if dual:
            xs = [u for u in diag["major_x_px"][0] if u is not None]
            if (
                k < xs[0] - 0.4 / meta["mm_px"]
                or k > xs[-1] + 0.4 / meta["mm_px"]
                or min(abs(k - v) for v in xs) <= max(1, 0.35 / meta["mm_px"])
            ):
                continue
        candidates = [
            (abs(x - k), j)
            for j, (x, u) in pts.items()
            if j % ev["major_mm"] == 0 and u == seg[k]
        ]
        if candidates and min(candidates)[0] > 0.6:
            extra.append(
                dict(
                    x_px=int(k),
                    nearest_id=min(candidates)[1],
                    segment=int(seg[k]),
                    verified="",
                )
            )
    table(
        out / "extra_peaks_review.csv",
        extra,
        ["x_px", "nearest_id", "segment", "verified"],
    )
    if dual:
        A, B, F, G = diag["bands_center_width"]
        h, w = img.shape[:2]
        for x in diag["detected_x_px"]:
            cv.line(img, (round(x), 0), (round(x), h - 1), (25, 135, 245), 1)
    for j, (x, k) in pts.items():
        major = j % ev["major_mm"] == 0
        X = round(x)
        y = round(
            ((ev["long_sector"][0] - cfg["theta_start_turn"]) % 1) * len(img) + roll[X]
        ) % len(img)
        if dual:
            y = round(A[0] * h) if major else round(F[0] * h)
            if major and not manual:
                X = round(diag["major_x_px"][0][j // ev["major_mm"]])
                xb = round(diag["major_x_px"][1][j // ev["major_mm"]])
                yb = round(B[0] * h)
                cv.line(img, (xb, yb), (xb, min(h - 1, yb + 12)), (20, 220, 80), 1)
        color = (20, 220, 80) if major else (10, 170, 255)
        cv.line(
            img,
            (X, max(0, y - 12) if major else y + (0 if dual else 20)),
            (X, y + 1 if major else y + (6 if dual else 26)),
            color,
            1,
        )
        if j % 10 == 0:
            cv.putText(
                img,
                str(j),
                (
                    max(0, min(X - 6, len(seg) - 26)),
                    max(13, y - 18 - (j // 10 % 2) * 17),
                ),
                0,
                0.36,
                color,
                1,
                cv.LINE_AA,
            )
    save(out / "ticks_overlay.png", img)
    plots(out, rows, drift, L)
    return measures_out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--ticks", type=Path)
    p.add_argument("--repeat-count", type=int)
    p.add_argument("--roi", nargs=2, type=float, metavar=("LEFT", "RIGHT"))
    p.add_argument("--bands", nargs=8, type=float)
    p.add_argument("--ruler-config", type=Path)
    p.add_argument("--mode", choices=("auto", "dual", "legacy"))
    args = p.parse_args()
    opts = (
        json.loads(args.ruler_config.read_text(encoding="utf-8-sig"))
        if args.ruler_config
        else {}
    )
    if args.roi:
        opts["roi"] = args.roi
    if args.bands:
        opts["bands"] = args.bands
    if args.mode:
        opts["ruler_mode"] = args.mode
    print(evaluate(args.run, args.ticks, args.repeat_count, opts))
