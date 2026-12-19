import csv
import numpy as np
import cv2 as cv
import gmcr_run as gm


def verify_flow(prev, cur, c, mask, model, diameter):
    """无速度先验的角点跟踪，基于共享中心的同轴近似，仅作自洽性诊断。"""
    src = cv.goodFeaturesToTrack(prev, 500, 0.02, 12, mask=mask, blockSize=9)
    if src is None:
        return np.empty(0)
    kw = dict(winSize=(31, 31), maxLevel=3, criteria=(3, 30, 0.01))
    dst, ok, _ = cv.calcOpticalFlowPyrLK(prev, cur, src, None, **kw)
    if dst is None or ok is None:
        return np.empty(0)
    back, back_ok, _ = cv.calcOpticalFlowPyrLK(cur, prev, dst, None, **kw)
    if back is None or back_ok is None:
        return np.empty(0)
    sel = (
        (ok.ravel() > 0)
        & (back_ok.ravel() > 0)
        & (np.linalg.norm((back - src).reshape(-1, 2), axis=1) < 0.5)
    )
    A = src.reshape(-1, 2)
    B = dst.reshape(-1, 2)
    for arr in (A, B):
        sel &= (
            np.linalg.norm(arr - model["principal_point_px"], axis=1)
            <= model["valid_radius_px"]
        )
    if not sel.any():
        return np.empty(0)
    K = np.array(model["K"])
    D = np.array(model["D"])

    def s(a):
        q = a[sel] - c + K[:2, 2]
        v = cv.fisheye.undistortPoints(q[:, None, :].copy(), K, D).reshape(-1, 2)
        return (0.5 * diameter) / np.linalg.norm(v, axis=1)

    return s(A) - s(B)


def get_center(cap, first, end, folder):
    ids = np.unique(np.linspace(first, end - 1, 6).astype(int))
    vals = []
    for idx in ids:
        cap.set(cv.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        val = gm.detect(frame) if ok else None
        vals.append(val if val is not None else (np.nan, np.nan))
    vals = np.asarray(vals)
    dist = np.linalg.norm(vals[None, :] - vals[:, None], axis=2)
    np.fill_diagonal(dist, np.inf)
    keep = (dist <= 8).any(axis=1)
    with (folder / "centers.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "cx", "cy", "keep"])
        w.writerows(zip(ids, *vals.T, keep))
    if keep.sum() < 2:
        raise ValueError(
            "缺少可用的管内中心观测，请检查输入区间，或用 --center 指定共享圆心。"
        )
    return np.median(vals[keep], axis=0)
