import csv, json
import cv2 as cv


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def table(path, rows, fields=None):
    keys = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csvw = csv.DictWriter(f, keys, extrasaction="ignore")
        csvw.writeheader()
        for r in rows:
            csvw.writerow(
                {
                    k: json.dumps(v, separators=(",", ":"))
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in r.items()
                }
            )


def save(path, img):
    cv.imencode(path.suffix, img)[1].tofile(str(path))
