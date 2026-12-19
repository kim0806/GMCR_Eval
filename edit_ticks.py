"""Interactive landmark correction with the Matplotlib zoom and pan toolbar."""

import argparse, json
from pathlib import Path
from pipeline import table
from evaluate import read
import numpy as np
import cv2 as cv


def main():
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    d = args.run
    fname = d / "manual.csv"
    points = {
        int(r["id_mm"]): float(r["x_px"])
        for r in read(fname if fname.exists() else d / "ticks_auto.csv")
        if r["x_px"].strip()
    }
    L = json.loads((d / "config.json").read_text(encoding="utf8"))["eval"]["length_mm"]
    img = cv.imdecode(np.fromfile(d / "panorama.png", np.uint8), 1)
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.imshow(img[:, :, ::-1])
    idx = 0
    marks = ax.scatter([], [], s=30, color="lime", marker="|")
    cursor = ax.axvline(0, color="orange", lw=1)

    def draw(saved=False):
        x = [v for v in points.values()]
        marks.set_offsets(np.column_stack([x, np.full(len(x), len(img) * 0.47)]))
        cursor.set_visible(idx in points)
        if idx in points:
            cursor.set_xdata([points[idx]] * 2)
        ax.set_title(
            f"ID {idx} mm / {L}    x={points.get(idx, '?')}    [g] go to ID   [a/d] -/+1   [q/e] -/+10   [x] clear   [w] save   "
            + ("Saved" if saved else "")
        )
        fig.canvas.draw_idle()

    def change(e):
        nonlocal idx
        if e.key in ["a", "d", "q", "e"]:
            idx = max(0, min(L, idx + {"a": -1, "d": 1, "q": -10, "e": 10}[e.key]))
        elif e.key == "g":
            try:
                idx = max(0, min(L, int(input("Landmark ID (mm): "))))
            except ValueError:
                return
        elif e.key == "x":
            points.pop(idx, None)
        elif e.key == "w":
            table(fname, [dict(id_mm=j, x_px=points.get(j, "")) for j in range(L + 1)])
        draw(e.key == "w")

    def click(e):
        if (
            e.inaxes == ax
            and e.button == 1
            and not getattr(fig.canvas.toolbar, "mode", "")
            and 0 <= e.xdata <= img.shape[1] - 1
        ):
            points[idx] = round(e.xdata, 3)
            draw()

    fig.canvas.mpl_disconnect(fig.canvas.manager.key_press_handler_id)
    fig.canvas.mpl_connect("key_press_event", change)
    fig.canvas.mpl_connect("button_press_event", click)
    draw()
    plt.show()


if __name__ == "__main__":
    main()
