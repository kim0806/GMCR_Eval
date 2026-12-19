"""Re-use one metric baseline per speed and generate a joint report."""

from pathlib import Path
import argparse
import ex_all_kb as gm
from summary import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path, required=True, help="Directory with source videos"
    )
    p.add_argument(
        "--baselines", type=Path, required=True, help="TubeStitch results root"
    )
    p.add_argument("--out", type=Path, default=Path("gmcr_results"))
    p.add_argument("--speed", type=int, nargs="+", help="optional speed subset")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--with-flow", action="store_true")
    a = p.parse_args()
    groups = {}
    for path in sorted(a.baselines.rglob("meta.json")):
        b = gm.load(path)
        if b.get("method") not in ("ptsad", "lhoo") or b.get("mode") != "metric":
            continue
        if a.speed and b["speed"] not in a.speed:
            continue
        groups.setdefault((b["file"], b["speed"]), []).append(path.parent)
    if not groups:
        p.error("未找到 metric 基线结果目录")
    if a.speed and set(a.speed) - {speed for _, speed in groups}:
        p.error("部分指定的速度没有 metric 结果")
    jobs = []
    for (file, speed), dirs in groups.items():
        src = a.input / file
        if not src.is_file():
            p.error(f"缺少原始视频 {src}")
        dest = a.out / f"{speed}_{src.stem}"
        if dest.exists() and any(dest.iterdir()):
            p.error(f"目录非空 {dest}，请另选 --out")

        def signature(d):
            m = gm.load(d / "meta.json")
            cfg = gm.load(d / "config.json")
            return [
                m["center_rc"],
                m["frames"],
                m["fps"],
                m["width"],
                cfg["scale"],
                cfg["diameter_mm"],
                cfg["eval"],
                cfg["metric"]["wh"],
                cfg["theta_start_turn"],
            ]

        if any(signature(d) != signature(dirs[0]) for d in dirs[1:]):
            p.error(f"{src.name} 对应的基线配置不一致，请分开处理")
        if len({gm.load(d / "meta.json")["method"] for d in dirs}) != len(dirs):
            p.error(f"{src.name} 存在重复基线，指定单个基线实验根目录")
        for d in dirs:
            b = gm.load(d / "meta.json")
            if (b.get("runs"), b.get("threads"), b.get("warmup_requested")) != (
                a.runs,
                a.threads,
                a.warmup,
            ):
                print(
                    f"注意：{d} 的重复轮次、线程或预热设置与本次不同或未记录，请核对后再比较效率。"
                )
        args = [
            str(src),
            "--from-baseline",
            str(dirs[0]),
            "--out",
            str(dest),
            "--runs",
            str(a.runs),
            "--warmup",
            str(a.warmup),
            "--threads",
            str(a.threads),
        ]
        if not a.with_flow:
            args += ["--no-flow"]
        jobs.append((gm.parse(args), dirs))
    roots = []
    for job, dirs in jobs:
        gm.main(job)
        roots.extend([job.out, *dirs])
        summarize(roots, a.out)
    print("Combined report:", (a.out / "summary.xlsx").resolve())


if __name__ == "__main__":
    main()
