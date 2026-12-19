"""批量执行同一速度下的 GMCR。放在 ex_all_kb.py 同目录，无需基线结果。

python batch_folder.py --input "/data/30mms" --out "/results/30mms" --speed 30 --diameter 17.73
工业管孔加 --no-ruler。默认每个视频单独检测圆心，手动圆心对本批全部视频生效。
"""
import argparse
import csv
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import ex_all_kb as gm

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mpg", ".mpeg", ".mts", ".m2ts", ".wmv", ".webm"}


def jobs_for(src, root, recursive):
    """递归模式保留相对路径。提前拒绝同一目录下会产生同名输出的视频。"""
    found = {}
    for path in sorted(src.rglob("*") if recursive else src.iterdir()):
        relative = path.relative_to(src)
        if (src in root.parents and root in path.parents) or any(p.startswith(".") for p in relative.parts):
            continue
        if path.suffix.lower() not in VIDEO_EXTS or not path.is_file():
            continue
        dest = root / relative.with_suffix("")
        key = unicodedata.normalize("NFC", str(dest)).casefold()
        if key in found:
            raise ValueError(f"输出目录重名，请先区分文件名：{found[key][0]} 和 {path}")
        found[key] = (path, dest)
    return list(found.values())


def process(job):
    dest = job.out
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        return {"status": "SKIPPED", "message": "已有同名文件或非空目录，未覆盖"}
    try:
        gm.main(job)
    except ValueError as err:
        if "缺少可用的管内中心观测" in str(err):
            return {"status": "NEED_CENTER", "message": str(err)}
        raise
    result = dest / "gmcr_kb"
    row, col = gm.load(result / "meta.json")["center_rc"]
    record = dict(status="OK", center_row=row, center_col=col)
    if not job.no_ruler:
        accuracy = gm.load(result / "accuracy.json")
        record.update(
            length_mm=accuracy["length_mm"],
            valid_1mm=accuracy["1mm"]["n"],
            valid_10mm=accuracy["10mm"]["n"],
        )
        if not accuracy["measurable"]:
            record.update(status="REVIEW_RULER", message="全景已生成，需复核刻度端点")
    return record


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="其余参数与 ex_all_kb.py 一致，例如 --metric、--frames 50 350、--no-flow、--center-rc 549 905。"
    )
    p.add_argument("--input", required=True, type=Path, help="同一速度的视频目录")
    p.add_argument("--out", required=True, type=Path, help="输出根目录，自动建立每段视频的子目录")
    p.add_argument("--speed", required=True, type=float, help="本批全部视频的扫描速度，单位 mm/s")
    p.add_argument("--recursive", action="store_true", help="递归处理并保留子目录层级")
    args, extra = p.parse_known_args(argv)
    src, root = args.input.expanduser().resolve(), args.out.expanduser().resolve()
    if not src.is_dir():
        p.error(f"输入目录不存在：{src}")
    try:
        jobs = jobs_for(src, root, args.recursive)
    except ValueError as err:
        p.error(str(err))
    if not jobs:
        p.error("没有找到视频，若视频位于子目录，请加 --recursive")

    # 每段独立解析，防止 settings 对参数的修改影响下一个视频。
    def parse_video(video, dest):
        return gm.parse([str(video), *extra, "--speed", str(args.speed), "--out", str(dest)])

    sample = parse_video(*jobs[0])
    if sample.from_baseline:
        p.error("需要沿用基线结果时请改用原 batch.py")
    gm.settings(sample)  # 在创建输出前校验全批通用参数和标定文件
    root.mkdir(parents=True, exist_ok=True)
    report = root / "batch_status.csv"
    if report.exists():
        report = root / datetime.now().strftime("batch_status_%Y%m%d_%H%M%S_%f.csv")
    counts = Counter()
    fields = ["video", "status", "center_row", "center_col", "length_mm",
              "valid_1mm", "valid_10mm", "out", "message"]
    with report.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, (video, dest) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {video.relative_to(src)}", flush=True)
            job = parse_video(video, dest)
            try:
                result = process(job)
            except Exception as err:
                result = dict(status="FAILED", message=f"{type(err).__name__}: {err}")
            counts[result["status"]] += 1
            writer.writerow(dict(video=str(video.relative_to(src)), out=str(dest), **result))
            f.flush()
            print(result["status"], result.get("message", ""), flush=True)
    print("批处理完成", dict(counts), "\n清单", report)
    return int(bool(counts["FAILED"] or counts["NEED_CENTER"]))


if __name__ == "__main__":
    raise SystemExit(main())
