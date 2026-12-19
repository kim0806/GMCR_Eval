"""GMCR reconstruction and ruler evaluation. The original --center order is x y."""

import os

for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[name] = "1"
import argparse, json, platform, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

import gmcr_run as gm
from diagnostics import get_center, verify_flow
from pipeline import dump, save, table
from evaluate import evaluate
from summary import summarize

ROOT = Path(__file__).resolve().parent
clock = time.perf_counter_ns


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def settings(a):
    model = load(a.calib)
    angle = 0.0
    ev = load(a.ruler_config or ROOT / "ruler.json")
    metric_lo = 234.0
    if a.from_baseline:
        b = load(a.from_baseline / "meta.json")
        cfg = load(a.from_baseline / "config.json")
        if b["mode"] != "metric" or b["method"] not in ("ptsad", "lhoo"):
            raise ValueError("请指定单个 1080p metric 基线结果目录")
        if b["file"] != a.video.name or b.get("frame_step", 1) != 1:
            raise ValueError("文件名或采样步长与基线不一致")
        if any(
            t is not None
            for t in (
                a.center,
                a.center_rc,
                a.frames,
                a.speed,
                a.start,
                a.end,
                a.width,
                a.height,
                a.diameter,
            )
        ):
            raise ValueError(
                "--from-baseline 自动读取中心、速度、帧区间与网格设置，不能重复指定"
            )
        scale = cfg["scale"]
        if scale.get("model") != model["model"] or any(
            not np.allclose(scale[k], model[k], rtol=1e-8, atol=1e-8)
            for k in ["kb_args", "image_size", "principal_point_px", "valid_radius_px"]
        ):
            raise ValueError("基线标定与当前 KB4 标定不一致，检查 --calib")
        a.metric = True
        a.width = cfg["metric"]["wh"][0]
        metric_lo = scale["min_radius_px"]
        a.center_rc = b["center_rc"]
        a.speed = b["speed"]
        a.diameter = cfg["diameter_mm"]
        a.frames = b["frames"]
        a.reference_fps = b["fps"]
        angle = cfg["theta_start_turn"]
        if not a.ruler_config:
            ev = cfg["eval"].copy()
    elif a.metric:
        angle = -0.124
    if a.speed is None:
        a.speed = 30.0
    if a.diameter is None:
        a.diameter = 17.73
    if a.width is None:
        a.width = 1000 if a.metric else 3000
    if a.height is None:
        a.height = round(a.width / 3) if a.metric else 1000
    if a.center_rc is not None:
        a.center = a.center_rc[::-1]
    if a.frames is not None and (a.start is not None or a.end is not None):
        raise ValueError("请只选 --frames 或 --start / --end")
    if (
        min(a.width, a.height) < 2
        or min(a.speed, a.diameter, a.runs, a.threads) <= 0
        or a.warmup < 0
        or not 0 < a.ratio < 1
    ):
        raise ValueError("请检查尺寸、速度、直径、计时参数或 ratio")
    for k in ["long_sector", "fine_sector", "cross_sector"]:
        lo, hi = ev[k]
        if not 0 <= lo < hi <= 1 or (hi - lo) * a.width < 1:
            raise ValueError(f"{k} 应为一圈内有效的角度比例区间")
    return model, angle, ev, metric_lo


def open_video(a):
    cap = cv.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise OSError(f"无法读取 {a.video}")
    fps = cap.get(cv.CAP_PROP_FPS)
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("无法读取真实 fps")
    if abs(fps - getattr(a, "reference_fps", fps)) > 0.001:
        raise ValueError("基线 fps 不一致")
    if abs(fps - 30) > 0.1:
        print(f"注意：实际输入 {fps:.4f} fps，沿用原文件帧率，不抽帧。")
    if a.frames is not None:
        first, end = a.frames
    else:
        first = round((a.start or 0) * fps)
        end = total if a.end is None else min(total, round(a.end * fps))
    if not 0 <= first < end <= total:
        raise ValueError(f"帧范围 [{first},{end}) 无效，总帧数 {total}")
    return cap, float(fps), first, end


def maps_for(a, shape, c, fps, angle, metric_lo):
    cfg = gm.configure(
        SimpleNamespace(
            calib=str(a.calib),
            kb=None,
            lut=None,
            valid_radius=None,
            speed=a.speed,
            diameter=a.diameter,
            width=a.width,
            height=a.height,
            ratio=a.ratio,
            s0=None,
            margin=0.5,
        )
    )
    if a.metric:
        # Match the midpoint of the metric baselines without making GMCR compute a whole unfolded frame.
        cx, cy = c
        h, w = shape[:2]
        hi = min(
            cx,
            cy,
            w - 1 - cx,
            h - 1 - cy,
            cfg.valid_radius - np.linalg.norm(c - cfg.principal),
        )
        _, _, near, far = gm.geometry(cfg, metric_lo, hi)
        cfg.s0 = (near + far) / 2
    maps, info = gm.make_maps(cfg, shape, c, fps)
    choose = {"legacy": maps["legacy"], "gmcr_kb": maps["gmcr_kb"]}
    r0 = np.mean(info["legacy_radius_first_last_px"])
    mx = info["calibrated_max_radius_from_center_px"]
    if r0 < mx:
        _, inverse, lo, hi = gm.geometry(cfg, info["r_min"], mx)
        s = float(inverse(r0))
        if lo + 0.5 + info["step_mm"] / 2 <= s <= hi - 0.5 - info["step_mm"] / 2:
            cfg.s0 = s
            other, meta = gm.make_maps(cfg, shape, c, fps)
            choose["matched_band"] = other["gmcr_kb"]
            info.update(
                matched_s0_mm=s,
                matched_r0_px=r0,
                matched_edge_radii_px=meta["kb_edge_radii_px"],
            )
    if "matched_band" not in choose:
        info["matched_band_skipped"] = "Outside usable KB4 support or safety margin"
        print("matched_band 超出标定有效范围，保留另外两项，不做外推。")
    if angle:
        # Rotate map rows at setup only, accounting for legacy's duplicated seam.
        for name, (x, y) in choose.items():
            size = a.width - int(name == "legacy")
            shift = round(angle * size)
            choose[name] = tuple(
                np.ascontiguousarray(m[(np.arange(a.width) + shift) % size])
                for m in (x, y)
            )
    return choose, info


def timed_step(img, xy, canvas, index, n):
    start = clock()
    j = index * n
    data = cv.remap(img, xy[0], xy[1], cv.INTER_LINEAR)
    stamp = clock()
    canvas[:, j : j + n] = data
    end = clock()
    return ((stamp - start) / 1e6, (end - stamp) / 1e6, (end - start) / 1e6)


def timing_summary(values):
    u, w, t = np.asarray(values).T
    return dict(
        unwrap_ms=float(u.mean()),
        write_ms=float(w.mean()),
        total_ms=float(t.mean()),
        std_ms=float(t.std()),
        p95_ms=float(np.percentile(t, 95)),
        fps_equiv=1000 / float(t.mean()),
    )


def save_gmcr_tiles(pan, video, folder):
    """按原始全景高度切正方形。余下不足一块时，补一张右端对齐的方图。"""
    side, width = pan.shape[:2]
    if width < side:
        print(f"GMCR 全景宽度 {width} 小于高度 {side}，保留原图，跳过切分。")
        return []

    starts = list(range(0, width - side + 1, side))
    if starts[-1] != width - side:
        starts.append(width - side)

    saved = []
    stem = Path(video).stem
    for i, x in enumerate(starts, start=1):
        path = folder / f"{stem}_{i}.png"
        save(path, pan[:, x : x + side])
        saved.append(path)
    print(f"GMCR 已保存 {len(saved)} 张 {side}×{side} 子图至 {folder}")
    return saved


def run_method(a, name, xy, first, end, fps, shape, info, folder, cfg, center):
    d = folder / name
    d.mkdir(exist_ok=True)
    n = info["columns"]
    count = end - first
    pan = np.empty((a.width, n * count, 3), np.uint8)
    # The slit intensity is derived from an actual source sample at the strip midpoint.
    # It is used for landmark identification only, never for assigning the measured scale.
    lo, hi = cfg["eval"]["long_sector"]
    band = (
        np.arange(
            round((lo - cfg["theta_start_turn"]) * a.width),
            round((hi - cfg["theta_start_turn"]) * a.width),
        )
        % a.width
    )
    summaries = []
    all_times = []
    offsets = []
    owner = []
    stamps = []
    cap = cv.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise OSError(a.video)
    try:
        if a.warmup:
            cap.set(cv.CAP_PROP_POS_FRAMES, first)
            for k in range(min(a.warmup, count)):
                ok, img = cap.read()
                if not ok:
                    raise IOError("预热解码失败")
                timed_step(img, xy, pan, k, n)
        for rep in range(a.runs):
            cap.set(cv.CAP_PROP_POS_FRAMES, first)
            vals = []
            for k in range(count):
                ok, img = cap.read()
                if not ok or img.shape != shape:
                    raise IOError(f"解码或画幅异常，源帧 {first + k}")
                # Time one method only. No codec, optical flow, plotting or file writes.
                rec = timed_step(img, xy, pan, k, n)
                vals.append(rec)
                all_times.append(
                    dict(
                        run=rep + 1,
                        frame=first + k,
                        unwrap_ms=rec[0],
                        write_ms=rec[1],
                        total_ms=rec[2],
                    )
                )
                if rep == 0:
                    ts = cap.get(cv.CAP_PROP_POS_MSEC) / 1000
                    if not np.isfinite(ts) or (
                        stamps and abs((ts - stamps[-1]) * fps - 1) > 0.2
                    ):
                        raise ValueError(
                            f"第 {first + k} 帧时间戳异常，请核实是否丢帧或为可变帧率"
                        )
                    stamps.append(ts)
                    j = k * n
                    x = j + n // 2
                    gray = float(
                        cv.cvtColor(
                            pan[band, x].reshape(-1, 1, 3), cv.COLOR_BGR2GRAY
                        ).mean()
                    )
                    offsets.append(
                        dict(
                            frame=first + k,
                            pts_s=ts,
                            x=x,
                            segment=0,
                            reset=0,
                            slit_gray=gray,
                            total_ms=rec[2],
                        )
                    )
                    owner.append(
                        dict(begin=j, end=j + n, frame=first + k, segment=0, roll=0)
                    )
            summaries.append(timing_summary(vals))
    finally:
        cap.release()
    metrics = {k: float(np.mean([r[k] for r in summaries])) for k in summaries[0]}
    metrics["fps_equiv"] = 1000 / metrics["total_ms"]
    metrics["run_std_ms"] = float(np.std([r["total_ms"] for r in summaries]))
    meta = dict(
        file=a.video.name,
        method=name,
        mode="gmcr_metric" if a.metric else "original",
        speed=a.speed,
        center_rc=list(map(float, center[::-1])),
        fps=fps,
        frames=[first, end],
        width=a.width,
        height=a.height,
        size_wh=list(shape[1::-1]),
        input_frames=count,
        output_width=pan.shape[1],
        frame_step=1,
        segments=1,
        mm_px=info["delta_mm"],
        columns_per_frame=n,
        diameter_mm=a.diameter,
        scale_status="nominal motion grid v/(fps*N), observed landmarks; no endpoint normalization",
        runs=a.runs,
        warmup=min(a.warmup, count),
        threads=cv.getNumThreads(),
        metrics=metrics,
        platform=platform.platform(),
        python=sys.version.split()[0],
        opencv=cv.__version__,
        numpy=np.__version__,
        frame_span_s=stamps[-1] - stamps[0],
        ruler_enabled=not a.no_ruler,
    )
    table(d / "offsets.csv", offsets)
    table(d / "ownership.csv", owner)
    table(d / "timing.csv", all_times)
    table(d / "repeats.csv", summaries)
    dump(d / "config.json", cfg)
    dump(d / "meta.json", meta)
    save(d / "panorama.png", pan)
    if name == "gmcr_kb":
        save_gmcr_tiles(pan, a.video, d)
    from panorama_axes import write_axes
    write_axes(d / "panorama_axes.png", pan, meta["mm_px"], name)
    del pan
    target = folder / (name + ".png")
    try:
        os.link(d / "panorama.png", target)
    except OSError:
        shutil.copyfile(d / "panorama.png", target)
    if not a.no_ruler:
        result = evaluate(d)
        print(
            name,
            "length_mm=",
            result["length_mm"],
            "n1=",
            result["1mm"]["n"],
            "n10=",
            result["10mm"]["n"],
        )
    print(name, round(metrics["total_ms"], 4), "ms/frame")
    return meta


def flow_report(a, folder, c, model, shape, first, end, info):
    cap = cv.VideoCapture(str(a.video))
    cap.set(cv.CAP_PROP_POS_FRAMES, first)
    mask = np.zeros(shape[:2], np.uint8)
    for r, col in [(362, 255), (245, 0)]:
        cv.circle(mask, tuple(np.rint(c).astype(int)), r, col, -1)
    prev = None
    rows = []
    try:
        for idx in range(first, end):
            ok, img = cap.read()
            if not ok:
                raise IOError(f"解码失败 {idx}")
            cur = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            if prev is not None:
                ds = verify_flow(prev, cur, c, mask, model, a.diameter)
                med = float(np.median(ds)) if len(ds) >= 20 else np.nan
                rows.append(
                    (
                        idx - 1,
                        idx,
                        len(ds),
                        med,
                        float(np.median(abs(ds - med))) if len(ds) >= 20 else np.nan,
                    )
                )
            prev = cur
    finally:
        cap.release()
    fields = ["from_frame", "to_frame", "tracks", "median_dz_mm", "mad_within_pair_mm"]
    table(folder / "flow.csv", [dict(zip(fields, r)) for r in rows], fields)
    z = np.array([r[3] for r in rows if np.isfinite(r[3])])
    if len(z):
        err = abs(z - info["step_mm"])
        info["flow"] = dict(
            valid_pairs=len(z),
            total_pairs=len(rows),
            tracks=int(sum(r[2] for r in rows)),
            median_mm=float(np.median(z)),
            mean_mm=float(z.mean()),
            mae_to_nominal_mm=float(err.mean()),
            median_abs_dev_to_nominal_mm=float(np.median(err)),
            p95_abs_dev_to_nominal_mm=float(np.percentile(err, 95)),
            median_speed_mm_s=float(np.median(z) * info["fps"]),
            median_pair_mad_mm=float(
                np.median([r[4] for r in rows if np.isfinite(r[3])])
            ),
        )


def main(a):
    model, angle, ev, metric_lo = settings(a)
    cv.setNumThreads(a.threads)
    cv.ocl.setUseOpenCL(False)
    folder = a.out
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(
            f"{folder} 非空，为保留上次的标注，请用 --out 指定另一目录"
        )
    cap, fps, first, end = open_video(a)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if a.center is None:
            c = np.array(get_center(cap, first, end, folder))
        else:
            c = np.array(a.center, float)
            table(
                folder / "centers.csv",
                [dict(frame="fixed", cx=c[0], cy=c[1], keep=True)],
            )
        cap.set(cv.CAP_PROP_POS_FRAMES, first)
        ok, img = cap.read()
        if not ok:
            raise IOError("首帧读取失败")
        shape = img.shape
    finally:
        cap.release()
    maps, info = maps_for(a, shape, c, fps, angle, metric_lo)
    info.update(
        video=a.video.name,
        diameter_mm=a.diameter,
        speed_mm_s=a.speed,
        frame_range_exclusive=[first, end],
        frames=end - first,
        fps=fps,
        W=a.width,
        H=a.height,
        ratio=a.ratio,
        nominal_grid_mm=(end - first) * a.speed / fps,
        metric=a.metric,
        methods=list(maps),
        center_source="baseline"
        if a.from_baseline
        else ("auto" if a.center is None else "manual"),
    )
    dump(folder / "calibration_used.json", model)
    for name, xy in maps.items():
        cfg = dict(eval=ev, theta_start_turn=angle, diameter_mm=a.diameter)
        meta = run_method(a, name, xy, first, end, fps, shape, info, folder, cfg, c)
        info.update(
            frame_span_s=meta["frame_span_s"],
            nominal_center_travel_mm=meta["frame_span_s"] * a.speed,
        )
    dump(folder / "tube_check.json", info)
    summarize([folder], folder)
    if not a.no_flow:
        flow_report(a, folder, c, model, shape, first, end, info)
        dump(folder / "tube_check.json", info)
    print("Results:", folder.resolve())


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--calib", type=Path, default=ROOT / "calibration.json")
    p.add_argument("--out", type=Path, default=Path("tube"))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--center", type=float, nargs=2, metavar=("CX", "CY"))
    g.add_argument("--center-rc", type=float, nargs=2, metavar=("ROW", "COL"))
    p.add_argument("--diameter", type=float)
    p.add_argument("--speed", type=float)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--frames", nargs=2, type=int)
    p.add_argument("--no-flow", action="store_true")
    p.add_argument(
        "--no-ruler", action="store_true", help="industrial video: skip ruler accuracy"
    )
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--metric",
        action="store_true",
        help="match metric baseline width and axial sampling reference",
    )
    p.add_argument(
        "--from-baseline", type=Path, help="one 1080p metric result directory"
    )
    p.add_argument("--ruler-config", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse())
