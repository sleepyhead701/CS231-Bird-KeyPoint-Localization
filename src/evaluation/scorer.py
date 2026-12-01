#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chấm Bài 3. Score = PCK@0,05 trên bộ phận nhìn thấy được (tối đa 1).

Id thiếu hoặc toạ độ không đọc được tính sai. Zip không có CSV hợp lệ: thoát 1.

  python3 score.py submission.zip --gt ground_truth_public.csv
  python3 scorer.py --selftest
"""
import argparse, csv, io, math, sys, zipfile

MAX_MEMBER = 20 * 1024 * 1024
MAX_TOTAL = 80 * 1024 * 1024


def parse_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        x = float(text)
    except ValueError:
        return None
    if x != x or abs(x) == float("inf"):
        return None
    return x


def score_rows(gt, sub):
    """gt: id -> (x, y, visible, box_size); sub: id -> (x, y). Chỉ chấm visible==1."""
    n = ok = 0
    for i, (x, y, vis, box) in gt.items():
        if vis != 1:
            continue
        n += 1
        pred = sub.get(i)
        if pred is None or pred[0] is None or pred[1] is None or box is None or box <= 0:
            continue
        dx = pred[0] - x
        dy = pred[1] - y
        if math.hypot(dx, dy) <= 0.05 * box:
            ok += 1
    return ok / n if n else 0.0


def _ignored(name):
    base = name.replace("\\", "/").split("/")[-1]
    path = name.replace("\\", "/")
    if not base or base.startswith(".") or base == "Thumbs.db":
        return True
    return path.startswith("__MACOSX/") or "/__MACOSX/" in path


def _read_csv_bytes(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None
    if not text.splitlines():
        return None
    return list(csv.DictReader(io.StringIO(text)))


def load_submission(path):
    if zipfile.is_zipfile(path):
        try:
            zf = zipfile.ZipFile(path)
        except zipfile.BadZipFile:
            return None
        with zf:
            members = [i for i in zf.infolist() if not i.is_dir() and not _ignored(i.filename)]
            total = 0
            blobs = []
            for info in members:
                if info.file_size > MAX_MEMBER:
                    return None
                total += info.file_size
                if total > MAX_TOTAL:
                    return None
                base = info.filename.replace("\\", "/").split("/")[-1]
                if base.lower().endswith(".csv"):
                    blobs.append((base, zf.read(info)))
        if not blobs:
            return None
        named = [b for b in blobs if b[0] == "submission.csv"]
        chosen = named if named else (blobs if len(blobs) == 1 else [])
        if len(chosen) != 1:
            return None
        rows = _read_csv_bytes(chosen[0][1])
    else:
        with open(path, "rb") as f:
            raw = f.read(MAX_MEMBER + 1)
        if len(raw) > MAX_MEMBER:
            return None
        rows = _read_csv_bytes(raw)
    if not rows or "id" not in rows[0] or "x" not in rows[0] or "y" not in rows[0]:
        return None
    sub = {}
    for r in rows:
        key = str(r.get("id", "")).strip()
        if not key or key in sub:
            continue
        sub[key] = (parse_float(r.get("x")), parse_float(r.get("y")))
    return sub or None


def load_gt(path):
    gt = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            for col in ("id", "x", "y", "visible", "box_size"):
                if col not in r:
                    raise SystemExit("đáp án cần cột id,x,y,visible,box_size")
            vis = parse_float(r["visible"])
            gt.setdefault(r["id"].strip(), (
                parse_float(r["x"]), parse_float(r["y"]),
                int(vis) if vis is not None else 0,
                parse_float(r["box_size"]),
            ))
    return gt


def score(solution, submission, row_id_column_name):
    try:
        gt = {}
        for _, r in solution.iterrows():
            key = str(r[row_id_column_name]).strip()
            vis = parse_float(r["visible"])
            gt.setdefault(key, (
                parse_float(r["x"]), parse_float(r["y"]),
                int(vis) if vis is not None else 0,
                parse_float(r["box_size"]),
            ))
        if row_id_column_name not in submission.columns or "x" not in submission.columns or "y" not in submission.columns:
            return 0.0
        sub = {}
        for _, r in submission.iterrows():
            key = str(r[row_id_column_name]).strip()
            if key and key not in sub:
                sub[key] = (parse_float(r["x"]), parse_float(r["y"]))
        return float(score_rows(gt, sub))
    except Exception:
        return 0.0


def selftest():
    gt = {"a": (0.0, 0.0, 1, 100.0), "b": (10.0, 0.0, 1, 100.0), "c": (0.0, 0.0, 0, 100.0)}
    assert score_rows(gt, {"a": (3.0, 0.0), "b": (10.0, 0.0)}) == 1.0
    assert score_rows(gt, {"a": (6.0, 0.0), "b": (10.0, 0.0)}) == 0.5
    assert score_rows(gt, {}) == 0.0
    import os, tempfile
    tmp = tempfile.mkdtemp(prefix="olpai-c3t3-")
    zpath = os.path.join(tmp, "sub.zip")
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["id", "x", "y"]); w.writerow(["a", "0", "0"]); w.writerow(["a", "9", "9"])
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("submission.csv", buf.getvalue())
        z.writestr("__MACOSX/._x.csv", b"x")
    assert load_submission(zpath)["a"] == (0.0, 0.0)
    empty = os.path.join(tmp, "empty.zip")
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("Thumbs.db", b"x")
    assert load_submission(empty) is None
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", nargs="?")
    ap.add_argument("--gt")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.submission or not a.gt:
        ap.error("cần submission và --gt")
    sub = load_submission(a.submission)
    if sub is None:
        print("bài nộp không hợp lệ", file=sys.stderr)
        raise SystemExit(1)
    gt = load_gt(a.gt)
    if not gt:
        print("đáp án rỗng", file=sys.stderr)
        raise SystemExit(1)
    vis = [i for i, v in gt.items() if v[2] == 1]
    missing = [i for i in vis if i not in sub]
    if missing:
        print(f"thiếu {len(missing)} bộ phận nhìn thấy (tính sai)", file=sys.stderr)
    s = score_rows(gt, sub)
    print(f"PCK@0.05={s:.6f}", file=sys.stderr)
    print(f"score={s:.6f}")


if __name__ == "__main__":
    main()
