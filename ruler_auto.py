"""Locate a two-sided ruler in a GMCR panorama. Positions are always measured peaks."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths


def peak_x(trace, k):
    a, b, c = trace[k - 1 : k + 2]
    den = a - 2 * b + c
    return float(k + np.clip((a - c) / (2 * den), -0.5, 0.5)) if den < 0 else float(k)


def longest_runs(x, pitch, count):
    # Only accept complete, isolated runs. Never select the best 51 of 52 regular ticks.
    breaks = np.flatnonzero(np.abs(np.diff(x) / pitch - 1) > 0.40) + 1
    for ids in np.split(np.arange(len(x)), breaks):
        if len(ids) == count:
            yield ids


def detect(g, mm_px, ev):
    """Preserve the sharp-ruler path. Retry weak major ticks only if no pair was found."""
    result, info = _detect(g, mm_px, ev)
    # An explicit prominence is a user override. Never retry ambiguous detections.
    if (
        result is None
        and "major_prominence" not in ev
        and info.get("paired_candidates") == 0
    ):
        retry, diagnostics = _detect(g, mm_px, dict(ev, major_prominence=12))
        diagnostics["first_pass_reason"] = info["reason"]
        diagnostics["contrast_retry"] = True
        return retry, diagnostics
    return result, info


def _detect(g, mm_px, ev):
    """Bands and ROI refer to the displayed panorama, not the camera frame."""
    h, w = g.shape
    step, length = ev["major_mm"], ev["length_mm"]
    count = length // step + 1
    unit = 1.0 / mm_px
    pitch = unit * step
    left, right = ev.get("roi", [0, 1])
    if not 0 <= left < right <= 1:
        raise ValueError("roi 必须为 [左,右]，0 至 1 的全景宽度比例")
    x0, x1 = round(left * w), round(right * w)
    limits = ev.get("bands")
    diag = dict(roi_px=[x0, x1], expected=count, method="dual_band", accepted=False)
    if x1 - x0 < count * 2 or unit < 2 or count < 4:
        return None, dict(diag, reason="Insufficient ruler support or image resolution")
    if limits is not None:
        if len(limits) != 8 or any(
            not 0 <= a < b <= 1 for a, b in zip(limits[::2], limits[1::2])
        ):
            raise ValueError("bands 需按长线A、长线B、细线A、细线B指定八个 0 至 1 比例")
        bands = [((a + b) / 2, b - a) for a, b in zip(limits[::2], limits[1::2])]
        scan = bands[:2]
    else:
        scan = [(i / 128, 0.018) for i in range(128)]
    major_min = float(ev.get("major_prominence", 24))
    fine_min = float(ev.get("dual_fine_prominence", 10))
    if not np.isfinite(major_min + fine_min) or min(major_min, fine_min) <= 0:
        raise ValueError("峰值显著性阈值须为正数")

    def profile(band):
        mid, span = band
        start, stop = round((mid - span / 2) * h), round((mid + span / 2) * h)
        if stop <= start:
            raise ValueError("周向检测带太窄")
        return g[np.arange(start, stop) % h, x0:x1].mean(axis=0)

    def peaks(trace, major):
        f = gaussian_filter1d(trace, max(0.40, unit * (0.17 if major else 0.085)))
        k, props = find_peaks(
            f,
            prominence=major_min if major else fine_min,
            distance=max(1, round(0.45 * (pitch if major else unit))),
        )
        return k, props["prominences"], f

    def major_x(trace, k):
        # Broad motion-blurred lines can have flat or rippled tops. Estimate
        # their center from both observed half-prominence crossings, not
        # the brightest pixel. Limit the search to one local main-tick period.
        radius = max(2, int(round(pitch * 0.48)))
        if k >= radius and k + radius < len(trace):
            width, _, lo, hi = peak_widths(
                trace, [k], rel_height=0.5, wlen=2 * radius + 1
            )
            if (
                1.15 * unit <= width[0] <= 0.62 * pitch
                and lo[0] > k - radius
                and hi[0] < k + radius
            ):
                return float((lo[0] + hi[0]) / 2)
        return peak_x(trace, k)

    runs, profiles = [], []
    for band in scan:
        raw = profile(band)
        k, strength, trace = peaks(raw, True)
        if len(k) < count - 2:
            continue
        dense = peaks(raw, False)[0] + x0
        profiles.append((band, k + x0, strength, trace, dense))
        for ids in longest_runs(k, pitch, count):
            xx = np.array([major_x(trace, int(i)) + x0 for i in k[ids]])
            # Reject rows through the dense 1 mm pattern. Minimum-distance
            # filtering alone can alias those ticks into a false 5 mm sequence.
            if np.count_nonzero((dense >= xx[0]) & (dense <= xx[-1])) > 0.55 * length:
                continue
            runs.append((band, xx, float(np.percentile(strength[ids], 25))))
    diag["candidate_runs"] = len(runs)

    # If neither edge has all marks, allow at most two isolated gaps per edge.
    # A gap is only a proposed label skip. The other edge must see the missing
    # tick, and no unpaired position enters the reported distances.
    def sparse_runs():
        for band, k, strength, trace, dense in profiles:
            gaps = np.diff(k) / pitch
            steps = np.rint(gaps).astype(int)
            ok = ((steps == 1) | (steps == 2)) & (np.abs(gaps - steps) <= 0.40)
            for ids in np.split(np.arange(len(k)), np.flatnonzero(~ok) + 1):
                if not count - min(2, count // 20) <= len(ids) < count:
                    continue
                labels = np.r_[0, np.cumsum(steps[ids[:-1]])]
                if labels[-1] != count - 1:
                    continue
                if (
                    np.count_nonzero((dense >= k[ids[0]]) & (dense <= k[ids[-1]]))
                    > 0.55 * length
                ):
                    continue
                xx = np.full(count, np.nan)
                xx[labels] = [major_x(trace, int(i) - x0) + x0 for i in k[ids]]
                yield band, xx, float(np.percentile(strength[ids], 25))

    def pairs():
        if not runs:
            partial = list(sparse_runs())
            diag["partial_runs"] = len(partial)
            for j, (anchor, obs, sa) in enumerate(partial):
                for other, second, sb in partial[j + 1 :]:
                    if not (np.isfinite(obs) | np.isfinite(second)).all():
                        continue
                    if np.nanmax(np.abs(obs - second)) > 0.38 * pitch:
                        continue
                    yield anchor, obs, sa, other, second, sb
            return
        for anchor, obs, sa in runs:
            for other, k, strength, trace, dense in profiles:
                if anchor == other:
                    continue
                if (
                    np.count_nonzero((dense >= obs[0]) & (dense <= obs[-1]))
                    > 0.55 * length
                ):
                    continue
                hits = np.flatnonzero(
                    (k >= obs[0] - 0.38 * pitch) & (k <= obs[-1] + 0.38 * pitch)
                )
                if not count - min(2, count // 20) <= len(hits) <= count:
                    continue
                match = np.abs(obs[:, None] - k[hits]) <= 0.38 * pitch
                if not (match.sum(0) == 1).all() or (match.sum(1) > 1).any():
                    continue
                valid = match.any(1)
                if not valid[0] or not valid[-1]:
                    continue
                second = np.full(count, np.nan)
                second[valid] = [major_x(trace, int(i) - x0) + x0 for i in k[hits]]
                yield anchor, obs, sa, other, second, float(
                    np.percentile(strength[hits], 25)
                )

    # Under motion blur, 1 mm marks can merge into a bright strip while
    # both rows of 5 mm tips remain distinct. Verify that the two rows
    # straddle this strip, not just two slices through the same row.
    def bright_interior(a, b, mid, A, B):
        left = int(np.ceil(max(A[0], B[0]))) - x0
        right = int(np.floor(min(A[-1], B[-1]))) - x0
        if right - left < count:
            return False

        def window_means(band):
            sig = profile(band)[left:right]
            # Broad windows tolerate skew and isolated reflections. They
            # are used for contrast only, never to assign landmark positions.
            n = min(12, count - 1)
            size = len(sig) // n
            return sig[: size * n].reshape(n, size).mean(axis=1)

        center = window_means((mid, 0.018))
        edges = np.maximum(window_means(a), window_means(b))
        return np.mean((center - edges) >= 4.0) >= 0.75

    options, coarse = [], []
    for anchor, obs, sa, other, second, sb in pairs():
        distance = (other[0] - anchor[0]) % 1
        if distance > 0.5:
            distance = 1 - distance
        if not 0.045 <= distance <= 0.40:
            continue
        if (other[0] - anchor[0]) % 1 <= 0.5:
            a, b, A, B = anchor, other, obs, second
        else:
            a, b, A, B = other, anchor, second, obs
        mid = (a[0] + distance / 2) % 1
        fk, _, _ = peaks(profile((mid, 0.014)), False)
        seq = fk[(fk + x0 > A[0]) & (fk + x0 < A[-1])]
        support = int(np.sum(np.abs(np.diff(seq) / unit - 1) < 0.43))
        matched = int(np.isfinite(A + B).sum())
        candidate = ((matched, min(sa, sb)), a, b, A, B, mid, distance)
        if support >= 0.25 * length:
            options.append(candidate)
        elif step == 5 and matched >= count - 2 and bright_interior(a, b, mid, A, B):
            coarse.append(candidate)
    major_only = not options and bool(coarse)
    if major_only:
        options = coarse
    diag["paired_candidates"] = len(options)
    if not options:
        return None, dict(diag, reason="No complete matched pair of long-tick bands")
    # Prefer contrast, never the smallest measured error.
    _, a, b, A, B, mid, distance = max(options, key=lambda s: s[0])
    M = (A + B) / 2
    for _, _, _, u, v, t, _ in options:
        if (
            np.nanmax(abs(M - (u + v) / 2)) > 0.48 * pitch
            or abs((t - mid + 0.5) % 1 - 0.5) > 0.06
        ):
            return None, dict(diag, reason="Ambiguous endpoints or multiple rulers")
    fine = (
        bands[2:]
        if limits is not None
        else [
            ((mid + sign * distance * 0.05) % 1, min(0.014, distance * 0.075))
            for sign in (-1, 1)
        ]
    )
    traces = [profile(z) for z in (a, b, *fine)]
    choices = []
    for f in traces[2:]:
        k, _, tr = peaks(f, False)
        choices.append(np.array([peak_x(tr, int(i)) + x0 for i in k]))
    points = {i * step: (float(q), 0) for i, q in enumerate(M) if np.isfinite(q)}
    unresolved = []
    for j, (x, y) in enumerate(zip(M, M[1:])):
        # Do not manufacture fine intervals from 5 mm anchors. Under
        # severe blur even regularly spaced small ripples may be artifacts.
        if major_only or not np.isfinite(x + y):
            unresolved.append(j * step)
            continue
        local = (y - x) / step
        P, Q = [f[(f > x + 0.42 * local) & (f < y - 0.42 * local)] for f in choices]
        if (
            len(P) != step - 1
            or len(Q) != step - 1
            or np.max(abs(P - Q)) > 0.42 * local
        ):
            unresolved.append(j * step)
            continue
        for i, q in enumerate((P + Q) / 2, 1):
            points[j * step + i] = (float(q), 0)
    observed = [[float(v) if np.isfinite(v) else None for v in side] for side in (A, B)]
    diag.update(
        accepted=True,
        major_count=int(np.isfinite(M).sum()),
        major_x_px=observed,
        unpaired_major_mm=[int(i * step) for i in np.flatnonzero(~np.isfinite(M))],
        bands_center_width=[list(z) for z in (a, b, *fine)],
        unresolved_start_mm=unresolved,
        detected_x_px=[float(M[0]), float(M[-1])],
        major_prominence=major_min,
        fine_prominence=fine_min,
    )
    diag["fine_intervals_1mm"] = int(sum(i + 1 in points for i in points))
    if not diag["fine_intervals_1mm"]:
        diag.update(
            method="dual_band_major_only",
            fine_status="unresolved",
            drift_basis="observed major ticks excluding origin",
            review="Verify both endpoints and the 5 mm IDs. No reliable 1 mm intervals.",
        )
    else:
        diag["fine_status"] = "partial" if unresolved else "complete"
    return (points, traces), diag
