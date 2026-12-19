"""Combine GMCR and TubeStitch metric outputs without modifying reconstruction files."""

from pathlib import Path
from collections import defaultdict
import argparse, json
import numpy as np
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill
from evaluate import read, stats
from pipeline import table


def load(f):
    return json.loads(f.read_text(encoding="utf8"))


def sheet(book, title, rows):
    ws = book.create_sheet(title)
    if not rows:
        ws.append(["无可用记录"])
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    ws.append(keys)
    for row in rows:
        ws.append([row.get(k) for k in keys])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="164C63")
        cell.font = Font(bold=True, color="FFFFFF")
    for i, k in enumerate(keys, 1):
        ws.column_dimensions[get_column_letter(i)].width = min(
            55,
            max(15, len(k) + 3, max(len(str(r.get(k, ""))) + 1 for r in rows)),
        )
    for line in ws.iter_rows(min_row=2):
        for cell in line:
            if isinstance(cell.value, float):
                cell.number_format = "0.0000"


def summarize(roots, out, include_paper=False, selected=None):
    out.mkdir(parents=True, exist_ok=True)
    files = set()
    for root in roots:
        files.update(p.resolve() for p in root.rglob("meta.json"))
    detail = []
    pairs = defaultdict(list)
    notes = []
    sections = defaultdict(list)
    for f in sorted(files):
        d = f.parent
        if not (d / "config.json").exists():
            continue
        m = load(f)
        if m.get("method") not in (
            "legacy",
            "gmcr_kb",
            "matched_band",
            "ptsad",
            "lhoo",
        ):
            continue
        if m.get("mode") == "paper" and not include_paper:
            continue
        if selected and m["method"] not in selected:
            continue
        cfg = load(d / "config.json")
        if "metrics" not in m or "eval" not in cfg:
            continue
        ev = cfg["eval"]
        timing = m["metrics"]
        is_ruler = m.get("ruler_enabled", True)
        if is_ruler and not (d / "accuracy.json").exists():
            raise ValueError(f"{d} 缺少 accuracy.json，请完成该组评价再合并")
        r = load(d / "accuracy.json") if is_ruler else {}
        mode = m["mode"]
        label = {
            "legacy": "GMCR-Uncal",
            "matched_band": "GMCR 同带",
            "gmcr_kb": "GMCR",
            "ptsad": "PTSAD",
            "lhoo": "LHOO",
        }[m["method"]]
        if m["method"] in ("ptsad", "lhoo"):
            label += "-" + mode
        ident = dict(video=m["file"], method=label, mode=mode, speed_mm_s=m["speed"])
        info = dict(
            **ident,
            annotation=r.get("annotation", "no_ruler"),
            measurable=int(r["measurable"]) if is_ruler else None,
            length_mm=r.get("length_mm"),
            signed_mm=r.get("signed_mm"),
            abs_mm=r.get("abs_mm"),
            relative_pct=r.get("relative_pct"),
        )
        for k in ["1mm", "10mm", "drift_mm"]:
            for stat in ["n", "mae", "rmse", "p95", "max"]:
                info[k + "_" + stat] = r.get(k, {}).get(stat)
            if k != "drift_mm":
                n = r.get(k, {}).get("n", 0)
                count = r.get(k, {}).get("available", 0)
                info[k + "_valid_pct"] = 100 * n / count if count else None
        info.update(
            repeat_pct=r.get("repeat_pct"),
            ms_per_frame=timing["total_ms"],
            fps_equiv=timing["fps_equiv"],
            p95_ms=timing["p95_ms"],
            frame_std_ms=timing["std_ms"],
            run_std_ms=timing.get("run_std_ms"),
            runs=m.get("runs", 1),
            threads=m.get("threads"),
            frames=m["input_frames"],
            source_fps=m["fps"],
            begin=m["frames"][0],
            end_exclusive=m["frames"][1],
            center_row=m["center_rc"][0],
            center_col=m["center_rc"][1],
            width_theta=m["width"],
            mm_per_px=m["mm_px"],
            segments=m["segments"],
            reference_mm=ev["length_mm"] if is_ruler else None,
            source_dir=str(d),
        )
        detail.append(info)
        grouping = (
            label,
            mode,
            m["speed"],
            m["width"],
            info["reference_mm"],
            m.get("threads"),
            m.get("runs", 1),
        )
        sections[grouping].append(info)
        notes.extend([dict(**ident, note=n) for n in r.get("notes", [])])
        if is_ruler:
            # Match clip identity, frames, coordinate convention and evaluation length.
            key = (
                m["file"],
                float(m["speed"]),
                tuple(m["frames"]),
                round(m["fps"], 3),
                tuple(round(z, 5) for z in m["center_rc"]),
                ev["length_mm"],
                cfg.get("diameter_mm", m.get("diameter_mm")),
                m["width"],
                tuple(m.get("size_wh", cfg.get("size_wh", []))),
            )
            raw = read(d / "intervals.csv")
            paired = {
                (int(q["pitch_mm"]), int(q["start_mm"])): float(q["error_mm"])
                for q in raw
            }
            pairs[key].append((ident, paired, info))
    if not detail:
        raise ValueError("没有找到对应的结果。请指定包含 meta.json 的结果目录。")
    common = []
    groups = []
    for key, methods in pairs.items():
        if len(methods) < 2:
            notes.append(
                dict(
                    **methods[0][0],
                    note="无相同视频、帧区间、帧率、圆心、管径、周向宽度与参考长度的可配对方法",
                )
            )
            continue
        shared = set.intersection(*(set(q) for _, q, _ in methods))
        labels = " | ".join(j["method"] for j, _, _ in methods)
        for ident, errors, info in methods:
            for pitch in (1, 10):
                keys = sorted(k for k in shared if k[0] == pitch)
                s = stats([errors[k] for k in keys])
                common.append(
                    dict(
                        **ident,
                        annotation=info["annotation"],
                        pitch_mm=pitch,
                        **s,
                        compared=labels,
                        start_ids=",".join(str(k[1]) for k in keys),
                        source_dir=info["source_dir"],
                    )
                )
    for (label, mode, speed, width, length, threads, runs), items in sections.items():
        good = [v for v in items if v["measurable"] == 1]
        t = float(np.mean([v["ms_per_frame"] for v in items]))
        groups.append(
            dict(
                method=label,
                mode=mode,
                speed_mm_s=speed,
                width_theta=width,
                reference_mm=length,
                threads=threads,
                runs=runs,
                sequences=len(items),
                measurable=len(good) if length else None,
                measurable_pct=100 * len(good) / len(items) if length else None,
                mean_abs_mm=float(np.mean([q["abs_mm"] for q in good]))
                if good
                else None,
                mean_rel_pct=float(np.mean([q["relative_pct"] for q in good]))
                if good
                else None,
                mean_ms=t,
                fps_equiv=1000 / t,
            )
        )
    table(out / "summary.csv", detail)
    table(
        out / "common_intervals.csv",
        common,
        None if common else ["video", "method", "pitch_mm", "n", "mae"],
    )
    table(out / "groups.csv", groups)
    book = Workbook()
    book.remove(book.active)
    sheet(book, "逐视频", detail)
    sheet(book, "共同区间", common)
    sheet(book, "按速度汇总", groups)
    sheet(book, "复核提示", notes)
    sheet(
        book,
        "字段说明",
        [
            dict(field=k, meaning=v)
            for k, v in [
                (
                    "annotation",
                    "auto_review_required 需核对刻度编号，manual 表示读取人工表",
                ),
                ("length_mm", "同段首尾物理标记的像素差乘以轴向尺度"),
                ("relative_pct", "绝对长度误差 / 参考长度 × 100，单位 %"),
                ("n / valid_pct", "有效区间数和比例，空值不表示零误差"),
                ("mae / rmse / p95 / max", "误差绝对值统计，单位 mm"),
                ("drift_mm", "从零刻度到各有效刻度的累计误差，统计排除零点"),
                ("共同区间", "相同视频条件下所有入选方法均有的区间，按编号求交集"),
                ("measurable_pct", "有可测首尾的序列占比，不能代替完整性人工判定"),
                (
                    "ms_per_frame / fps_equiv",
                    "单帧计算耗时与等效吞吐量，排除解码、初始化、评价及写盘",
                ),
                ("按速度汇总", "每个输入序列等权，重复运行同一文件不会产生独立样本"),
            ]
        ],
    )
    book.save(out / "summary.xlsx")
    return detail


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("comparison"))
    p.add_argument("--include-paper", action="store_true")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["legacy", "gmcr_kb", "matched_band", "ptsad", "lhoo"],
    )
    a = p.parse_args()
    rows = summarize(a.roots, a.out, a.include_paper, a.methods)
    print(len(rows), "rows", a.out / "summary.xlsx")
