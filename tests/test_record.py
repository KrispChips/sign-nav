"""record.py folders: written by the recorder's format, replayed by sources (main.py --source)."""
import csv
import json

import cv2
import numpy as np

from signnav import record
from signnav.sources import Camera, RecordedImu, is_recording, video_frames


def _make(folder, n=20, fps=6.0, t0=1000.0):
    """A recording as record.py writes it: n frames at fps, yaw = 10 deg/s, motion at 60 Hz."""
    offsets, data = [], b""
    for i in range(n):
        img = np.full((64, 48, 3), i * 10 % 255, np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        offsets.append((len(data), len(buf)))
        data += buf.tobytes()
    (folder / "frames.mjpeg").write_bytes(data)
    with open(folder / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "t", "t_pc", "offset", "size"])
        for i, (off, size) in enumerate(offsets):
            w.writerow([i, t0 + i / fps, t0 + i / fps + 0.2, off, size])
    with open(folder / "motion.jsonl", "w") as f:
        for k in range(int(n / fps * 60) + 60):
            t = t0 - 0.5 + k / 60
            f.write(json.dumps({"yaw_deg": 10 * (t - t0), "t": t, "acc_v": 0.0, "t_pc": t + 0.2}) + "\n")
    (folder / "events.jsonl").write_text(json.dumps({"event": "button", "t": t0 + 1.0, "t_pc": t0 + 1.2}) + "\n")


def test_replay_times_and_yaw(tmp_path):
    _make(tmp_path)
    assert is_recording(tmp_path)
    imu = RecordedImu(str(tmp_path))
    frames = list(video_frames(str(tmp_path), Camera(None, 70), imu, fps=3.0))
    ts = [f.t for f in frames]
    assert ts[0] == 0.0                                   # t = 0 at the first frame
    assert all(b - a >= 1 / 3 - 1e-6 for a, b in zip(ts, ts[1:]))
    for f in frames:                                      # yaw on the frames' clock
        assert abs(f.yaw_deg - 10 * f.t) < 0.2
    assert frames[0].image.shape[:2] == (64, 48)


def test_load_and_info(tmp_path, capsys):
    _make(tmp_path)
    frames, motion, events, meta = record.load(str(tmp_path))
    assert len(frames) == 20 and motion and events[0]["event"] == "button"
    jpeg = record.read_jpeg(str(tmp_path), frames[3])
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) is not None
    record.info(type("A", (), {"folder": str(tmp_path)})())
    out = capsys.readouterr().out
    assert "20 over" in out and "button" in out


def test_not_a_recording(tmp_path):
    assert not is_recording(tmp_path)
    assert not is_recording(tmp_path / "missing")
