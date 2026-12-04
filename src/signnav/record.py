"""Record a walk from the phone app: glasses frames, head motion and the user's input, on one
clock, for replays (docs/step2-memory.md, work item 0).

  sign-nav-record --phone <phone>                  # Ctrl+C to stop
  sign-nav-record --phone <phone> --note "research building, entrance to 014-190"
  sign-nav-record info data/recordings/2026-12-03_1412
  sign-nav-record export data/recordings/2026-12-03_1412 --video walk_rec.mp4
  sign-nav --source data/recordings/2026-12-03_1412 --hfov 70 ...   # replay (yaw included)

<phone> as for main.py (docs/LIVE.md): its Tailscale name / IP, or localhost with adb forward.
Nothing is decoded or re-encoded: frames are saved exactly as the phone sends them.

The folder:
  meta.json       phone, note, start/stop time, counts
  frames.mjpeg    the JPEGs back to back, as received
  frames.csv      i, t (phone time the frame was made, X-Time header; else PC time), t_pc,
                  offset, size
  motion.jsonl    every motion line from :9003 plus "t_pc": yaw_deg, t (phone time), and with
                  the current app ts, acc_v, acc, gyro, mag, quat (raw glasses IMU, ~60 Hz)
  events.jsonl    the user's input from :9002 plus "t_pc": speech ("text"), the Read it button,
                  glasses gestures. Press Read it (or say "mark") at each junction while walking:
                  the marks help label the route afterwards.

The recorder also says "Recording started" / "Recording stopped" through the phone. It can run
next to a live main.py (the phone serves several PCs)."""
import argparse
import csv
import json
import os
import signal
import socket
import threading
import time
from datetime import datetime

from signnav.live import parse_addr


class _Link(threading.Thread):
    """Reconnecting TCP client; `session(sock)` runs while connected."""

    def __init__(self, addr, name, stop):
        super().__init__(daemon=True)
        self.addr, self.name, self.stop_ev = addr, name, stop
        self.connected = False
        self.sock = None

    def run(self):
        warned = False
        while not self.stop_ev.is_set():
            try:
                s = socket.create_connection(self.addr, timeout=5)
                s.settimeout(1.0)
            except OSError as e:
                if not warned:
                    print(f"[{self.name}] waiting for {self.addr[0]}:{self.addr[1]} ({e})", flush=True)
                    warned = True
                self.stop_ev.wait(2.0)
                continue
            self.sock, self.connected, warned = s, True, False
            print(f"[{self.name}] connected", flush=True)
            try:
                self.session(s)
            except OSError as e:
                if not self.stop_ev.is_set():
                    print(f"[{self.name}] lost ({e}); reconnecting", flush=True)
            finally:
                self.connected = False
                self.sock = None
                try:
                    s.close()
                except OSError:
                    pass
            self.stop_ev.wait(1.0)

    def lines(self, s):
        buf = b""
        while not self.stop_ev.is_set():
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                raise OSError("closed by the phone")
            buf += chunk
            *done, buf = buf.split(b"\n")
            yield from done


class JsonLog(_Link):
    """Every JSON line from the phone -> a .jsonl file, with "t_pc" added."""

    def __init__(self, addr, name, stop, path):
        super().__init__(addr, name, stop)
        self.f = open(path, "a", encoding="utf-8")
        self.n, self.last = 0, None
        self.lock = threading.Lock()

    def session(self, s):
        for line in self.lines(s):
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            msg["t_pc"] = round(time.time(), 4)
            with self.lock:
                self.f.write(json.dumps(msg) + "\n")
                self.n += 1
                self.last = msg
                if self.n % 60 == 0:
                    self.f.flush()

    def close(self):
        with self.lock:
            self.f.flush()
            self.f.close()


class Events(JsonLog):
    """:9002: logs the user's input; can also send a sentence for the phone to speak."""

    def say(self, text):
        s = self.sock
        if s is None:
            return False
        try:
            s.sendall((json.dumps({"text": text, "kind": "sign", "t": time.time(), "ttl_s": 30}) + "\n").encode())
            return True
        except OSError:
            return False

    def session(self, s):
        if not getattr(self, "greeted", False):
            self.greeted = self.say("Recording started.")
        super().session(s)


class Frames(threading.Thread):
    """http://<phone>:8080/frames.mjpg -> frames.mjpeg + frames.csv, bytes untouched."""

    def __init__(self, addr, stop, folder):
        super().__init__(daemon=True)
        self.addr, self.stop_ev = addr, stop
        self.data = open(os.path.join(folder, "frames.mjpeg"), "ab")
        self.index_f = open(os.path.join(folder, "frames.csv"), "a", newline="")
        self.index = csv.writer(self.index_f)
        if self.index_f.tell() == 0:
            self.index.writerow(["i", "t", "t_pc", "offset", "size"])
        self.n, self.offset, self.stamped = 0, self.data.tell(), 0
        self.connected = False
        self.lock = threading.Lock()

    def run(self):
        warned = False
        while not self.stop_ev.is_set():
            try:
                s = socket.create_connection(self.addr, timeout=5)
                s.settimeout(5.0)
                s.sendall(f"GET /frames.mjpg HTTP/1.1\r\nHost: {self.addr[0]}\r\n\r\n".encode())
                f = s.makefile("rb")
                status = f.readline()
                if b" 200" not in status:
                    raise OSError(f"bad reply {status!r}")
                while f.readline() not in (b"\r\n", b"\n", b""):
                    pass
            except OSError as e:
                if not warned:
                    print(f"[frames] waiting for {self.addr[0]}:{self.addr[1]} ({e})", flush=True)
                    warned = True
                self.stop_ev.wait(2.0)
                continue
            print("[frames] connected", flush=True)
            self.connected, warned = True, False
            try:
                self._parts(f)
            except (OSError, ValueError) as e:
                if not self.stop_ev.is_set():
                    print(f"[frames] lost ({e}); reconnecting", flush=True)
            finally:
                self.connected = False
                try:
                    s.close()
                except OSError:
                    pass

    def _parts(self, f):
        while not self.stop_ev.is_set():
            line = f.readline()
            if not line:
                raise OSError("stream ended")
            if not line.startswith(b"--"):
                continue
            headers = {}
            while True:
                h = f.readline()
                if not h:
                    raise OSError("stream ended")
                if h in (b"\r\n", b"\n"):
                    break
                k, _, v = h.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()
            size = int(headers["content-length"])
            jpeg = f.read(size)
            if len(jpeg) < size:
                raise OSError("stream ended mid-frame")
            t_pc = time.time()
            t = float(headers["x-time"]) if "x-time" in headers else t_pc
            with self.lock:
                self.data.write(jpeg)
                self.index.writerow([self.n, f"{t:.4f}", f"{t_pc:.4f}", self.offset, size])
                self.offset += size
                self.n += 1
                self.stamped += "x-time" in headers
                if self.n % 30 == 0:
                    self.data.flush()
                    self.index_f.flush()

    def close(self):
        with self.lock:
            self.data.close()
            self.index_f.close()


def record(a):
    host = a.phone
    folder = a.out or os.path.join("data", "recordings", datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    meta = dict(phone=host, note=a.note, started=datetime.now().isoformat(timespec="seconds"),
                started_unix=time.time(), format=1)
    stop = threading.Event()
    frames = Frames(parse_addr(f"{host}:{a.http_port}", a.http_port), stop, folder)
    motion = JsonLog(parse_addr(f"{host}:{a.imu_port}", a.imu_port), "motion", stop,
                     os.path.join(folder, "motion.jsonl"))
    events = Events(parse_addr(f"{host}:{a.speech_port}", a.speech_port), "events", stop,
                    os.path.join(folder, "events.jsonl"))
    for th in (frames, motion, events):
        th.start()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    print(f"recording to {folder}  (Ctrl+C to stop)", flush=True)
    t0, seen_events, last = time.time(), 0, (0, 0, time.time())
    if a.seconds:
        threading.Timer(a.seconds, stop.set).start()
    while not stop.wait(1.0):
        while seen_events < events.n:      # echo the user's input as it comes
            seen_events = events.n
            ev = events.last or {}
            print(f"  [input] {ev.get('event')}: {ev.get('text', ev.get('direction', ''))}", flush=True)
        if int(time.time() - t0) % 5 == 0:
            now = time.time()
            df, dm, dt = frames.n - last[0], motion.n - last[1], max(1e-3, now - last[2])
            last = (frames.n, motion.n, now)
            m = motion.last or {}
            extra = "" if "acc_v" in m else ("  (no acceleration: update the phone app)" if m else "")
            print(f"{now - t0:6.0f}s  frames {frames.n} ({df / dt:.1f}/s{'' if frames.connected else ', DISCONNECTED'})"
                  f"  motion {motion.n} ({dm / dt:.0f}/s{'' if motion.connected else ', DISCONNECTED'})"
                  f"  yaw {m.get('yaw_deg', '-')}  inputs {events.n}{extra}", flush=True)
    events.say("Recording stopped.")
    time.sleep(0.5)
    meta.update(stopped=datetime.now().isoformat(timespec="seconds"), stopped_unix=time.time(),
                frames=frames.n, frames_with_phone_time=frames.stamped, motion_lines=motion.n,
                events=events.n)
    frames.close(); motion.close(); events.close()
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"\nsaved {folder}")
    info(argparse.Namespace(folder=folder))


# ---------------------------------------------------------------- reading a recording

def load(folder):
    """-> (frames [dict i, t, t_pc, offset, size], motion [dict], events [dict], meta)."""
    with open(os.path.join(folder, "frames.csv"), newline="") as f:
        frames = [dict(i=int(r["i"]), t=float(r["t"]), t_pc=float(r["t_pc"]), offset=int(r["offset"]),
                       size=int(r["size"])) for r in csv.DictReader(f)]

    def jl(name):
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    meta = {}
    if os.path.exists(os.path.join(folder, "meta.json")):
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    return frames, jl("motion.jsonl"), jl("events.jsonl"), meta


def is_recording(path):
    return os.path.isdir(str(path)) and os.path.exists(os.path.join(str(path), "frames.csv"))


def read_jpeg(folder, fr, fh=None):
    own = fh is None
    fh = fh or open(os.path.join(folder, "frames.mjpeg"), "rb")
    fh.seek(fr["offset"])
    data = fh.read(fr["size"])
    if own:
        fh.close()
    return data


def info(a):
    import numpy as np
    frames, motion, events, meta = load(a.folder)
    print(f"{a.folder}: {meta.get('note') or ''}")
    if not frames:
        print("  no frames")
        return
    t = np.array([f["t"] for f in frames])
    dur = t[-1] - t[0]
    gaps = np.diff(t)
    print(f"  frames  {len(frames)} over {dur:.1f} s = {len(frames) / max(dur, 1e-6):.1f}/s; "
          f"gaps > 1 s: {int((gaps > 1).sum())} (longest {gaps.max() if len(gaps) else 0:.1f} s); "
          f"phone-stamped: {meta.get('frames_with_phone_time', '?')}")
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(read_jpeg(a.folder, frames[0]), np.uint8), cv2.IMREAD_COLOR)
        print(f"  frame size {img.shape[1]}x{img.shape[0]}")
    except Exception as e:     # noqa: BLE001 - info only
        print(f"  first frame unreadable: {e}")
    if motion:
        tm = np.array([m["t"] for m in motion])
        yaw = np.array([m["yaw_deg"] for m in motion])
        fields = sorted({k for m in motion[:50] for k in m})
        print(f"  motion  {len(motion)} lines = {len(motion) / max(tm[-1] - tm[0], 1e-6):.0f}/s; "
              f"fields {', '.join(fields)}")
        print(f"          yaw {yaw.min():.0f}..{yaw.max():.0f} deg; overlap with frames "
              f"{max(0.0, min(tm[-1], t[-1]) - max(tm[0], t[0])):.0f} s")
        av = np.array([m["acc_v"] for m in motion if "acc_v" in m])
        if len(av):
            print(f"          acc_v std {av.std():.2f} (walking bob; ~0 = standing still)")
        else:
            print("          no acceleration (phone app older than the recorder): no steps")
    else:
        print("  motion  none (no yaw)")
    print(f"  input   {len(events)} events")
    for e in events:
        print(f"          {e['t'] - t[0]:7.1f} s  {e.get('event')}: {e.get('text', e.get('direction', ''))}")


def export(a):
    """A viewable mp4 at the recording's real timing (frames held until the next), with time and
    yaw drawn on it."""
    import cv2
    import numpy as np
    frames, motion, _, _ = load(a.folder)
    if not frames:
        raise SystemExit("no frames")
    tm = np.array([m["t"] for m in motion]) if motion else None
    yaw = np.array([m["yaw_deg"] for m in motion]) if motion else None
    fps, t0 = a.fps, frames[0]["t"]
    out, k = None, 0
    with open(os.path.join(a.folder, "frames.mjpeg"), "rb") as fh:
        n_out = int((frames[-1]["t"] - t0) * fps) + 1
        img = None
        for j in range(n_out):
            tj = t0 + j / fps
            while k < len(frames) and frames[k]["t"] <= tj:
                img = cv2.imdecode(np.frombuffer(read_jpeg(a.folder, frames[k], fh), np.uint8), cv2.IMREAD_COLOR)
                k += 1
            if img is None:
                continue
            if out is None:
                out = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            vis = img.copy()
            label = f"t={tj - t0:6.1f}s"
            if tm is not None:
                label += f"  yaw={np.interp(tj, tm, yaw):+.0f}"
            cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            out.write(vis)
    if out is not None:
        out.release()
    print(f"wrote {a.video}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("record", help="(default) record from the phone")
    for p in (ap, r):
        p.add_argument("--phone", help="the phone's address (Tailscale name / IP, or localhost)")
        p.add_argument("--out", help="folder (default data/recordings/<date_time>)")
        p.add_argument("--note", default="", help="free text kept in meta.json (where, which route)")
        p.add_argument("--http-port", type=int, default=8080)
        p.add_argument("--speech-port", type=int, default=9002)
        p.add_argument("--imu-port", type=int, default=9003)
        p.add_argument("--seconds", type=float, help="stop after this long (default: at Ctrl+C)")
    i = sub.add_parser("info", help="summary of a recording")
    i.add_argument("folder")
    e = sub.add_parser("export", help="a viewable mp4 with time and yaw")
    e.add_argument("folder")
    e.add_argument("--video", required=True)
    e.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.cmd in (None, "record"):
        if not a.phone:
            ap.error("--phone is required to record")
        record(a)
    else:
        {"info": info, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
