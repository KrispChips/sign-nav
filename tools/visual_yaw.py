"""Head yaw from the video itself, for recordings without IMU (walk.mp4): the camera's rotation
between frames from tracked features (essential matrix), its component about the vertical
axis summed up. Writes a CSV `t,yaw_deg` that main.py reads with --imu (yaw increases when
turning right, as everywhere in sign-nav). Step 2 development stand-in until a recording with
the glasses' gyro exists (docs/step2-memory.md); it drifts and is checked against one.

  python tools/visual_yaw.py walk.mp4 --hfov 69 --out walk_yaw.csv
  python main.py --source walk.mp4 --hfov 69 --imu walk_yaw.csv ...

Method: frames at --fps, scaled to --width; Shi-Tomasi corners tracked with pyramidal LK
(forward-backward checked); E with RANSAC on the pinhole K from hfov; R from recoverPose.
The vertical axis is the camera's y (image down) assumed roughly upright; yaw rate is the
rotation about it. Frames with too few inliers count as no rotation (logged)."""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def yaw_between(p0, p1, K):
    """Rotation about the camera's vertical axis from frame 0 to frame 1 (deg, + = right), and
    the RANSAC inlier count."""
    E, mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return None, 0
    n, R, _, mask = cv2.recoverPose(E, p0, p1, K, mask=mask)
    # R maps frame-0 camera coordinates to frame-1 (x1 = R x0 + t). After a right turn a point
    # straight ahead, (0, 0, 1), appears to the left: x1 = R[:, 2] has R[0, 2] < 0.
    return float(-np.degrees(np.arctan2(R[0, 2], R[2, 2]))), int(n)


def track(prev, cur, max_corners=400):
    p0 = cv2.goodFeaturesToTrack(prev, max_corners, 0.01, 8)
    if p0 is None or len(p0) < 12:
        return None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 1.0)
    return p0[ok, 0], p1[ok, 0]


def visual_yaw(path, hfov, fps=10.0, width=480, min_inliers=25):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    rows, prev, K, yaw, next_t, weak = [], None, None, 0.0, 0.0, 0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t + 1e-6 < next_t:
            continue
        next_t += 1.0 / fps
        ok, img = cap.retrieve()
        if not ok:
            break
        s = width / img.shape[1]
        g = cv2.cvtColor(cv2.resize(img, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        if K is None:
            h, w = g.shape
            f = (w / 2) / np.tan(np.radians(hfov) / 2)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
        if prev is not None:
            p0, p1 = track(prev, g)
            d, n = (None, 0) if p0 is None or len(p0) < min_inliers else yaw_between(p0, p1, K)
            if d is None or n < min_inliers:
                weak += 1
            else:
                yaw += d
        rows.append((t, yaw))
        prev = g
    cap.release()
    return rows, weak


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--hfov", type=float, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows, weak = visual_yaw(a.video, a.hfov, a.fps, a.width)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "yaw_deg"])
        for t, y in rows:
            w.writerow([f"{t:.3f}", f"{y:.2f}"])
    print(f"{len(rows)} samples over {rows[-1][0]:.1f} s, yaw {min(y for _, y in rows):.0f}.."
          f"{max(y for _, y in rows):.0f} deg; {weak} frame pairs without a usable estimate -> {a.out}")


if __name__ == "__main__":
    main()
