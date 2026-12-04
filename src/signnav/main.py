"""Sign reading demo: frames -> detect -> track/best-sighting -> rectify -> Gemma -> speech,
plus hallway opening detection from monocular depth on the same frames.

  sign-nav --source walk.mov --imu walk_imu.csv --show
  sign-nav --source http://<phone>:8080/frames.mjpg --speak-to <phone>:9002 \
      --imu-from <phone>:9003 --hfov 70 --out-video live.mp4     (live, see docs/LIVE.md)
"""
import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from signnav.direction import Heading, describe, mounting
from signnav.sources import Camera, ImuTrack, RecordedImu, UdpImu, is_recording, video_frames
from signnav.tracker import Tracker


class Announcer:
    """Speaks in a background thread; skips repeats within `cooldown` seconds. With `remote`
    (live.PhoneSpeaker) sentences go to the phone app, which speaks them through the glasses,
    instead of the PC's speakers. `kind` is "sign" or "place" (hallways etc.): the phone drops a
    place warning that waited too long to be said."""

    def __init__(self, enabled=True, cooldown=20.0, remote=None):
        self.q, self.recent, self.cooldown = queue.Queue(), {}, cooldown
        self.enabled, self.remote = enabled, remote
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text, dedupe=True, kind="sign"):
        now = time.time()
        if dedupe and now - self.recent.get(text, -1e9) < self.cooldown:
            return
        self.recent[text] = now
        print(f"[SPEAK] {text}", flush=True)
        if self.remote is not None:
            self.remote.send(text, kind)
        elif self.enabled:
            self.q.put(text)

    def earcon(self, name, kind="place"):
        """A short sound (e.g. "junction") through the phone; on the PC only printed."""
        print(f"[EARCON] {name}", flush=True)
        if self.remote is not None:
            self.remote.send("", kind, earcon=name)

    def _run(self):
        engine = None
        if sys.platform != "darwin":
            try:
                import pyttsx3
                engine = pyttsx3.init()
            except Exception as e:  # noqa: BLE001
                print(f"[tts] disabled: {e}")
        while True:
            text = self.q.get()
            if sys.platform == "darwin":
                subprocess.run(["say", text])
            elif engine:
                engine.say(text); engine.runAndWait()


def _legibility_label(m, d, model):
    """Short status for the video overlay: measured text height vs this angle's threshold."""
    h = "no text" if m.h_p25 is None else f"{m.h_p25:.0f}/{model.h_star(m.angle):.0f}px"
    if d.action == "approach" and d.scale_needed and d.scale_needed != float("inf"):
        if d.scale_needed <= 1.01:   # big enough, waiting for 2 of 3 sightings / lines to settle
            return f"{h} legible, confirming"
        return f"{h} closer x{d.scale_needed:.1f}"
    return f"{h} {d.action.replace('_', ' ')}"


GOAL_REASK_S = 30.0   # no answer to "Where would you like to go?" for this long: ask again


def ask_goal(speaker, typed, glog, chat):
    """Ask where the user wants to go and confirm it (goal_intake.GoalIntake): by voice on the
    phone when connected, else typed on the PC (`typed`: queue of lines, None = stdin closed).
    Returns the finished GoalIntake (.goal, or None when the user wants every sign read)."""
    from signnav.goal_intake import GoalIntake
    intake = GoalIntake()
    phone = speaker.remote
    if phone is not None and typed is None and not phone.connected.is_set():
        print("[goal] waiting for the phone, then asking where to go ...", flush=True)
        phone.connected.wait()
    if phone is None:
        print("[goal] type where the user wants to go (a room number, a name, or both)", flush=True)

    def say(text):
        speaker.say(text, dedupe=False)
        chat.guide(0.0, None, text, "goal")

    say(intake.start())
    asked = time.time()
    while not intake.done:
        heard = []
        if phone is not None:
            for ev in phone.drain_events():
                if ev["event"] == "speech" and str(ev.get("partial", "")).lower() != "true":
                    heard.append(str(ev.get("text", "")))
        while typed is not None and not typed.empty():
            line = typed.get()
            if line is None and phone is None:     # nobody left to answer
                print("[goal] input closed before a goal was given: reading every sign")
                intake.done, intake.no_goal = True, True
                return intake
            if line is not None:
                heard.append(line)
        for h in heard:
            reply = intake.hear(h)
            glog.write(json.dumps(dict(stage="goal", heard=h, said=reply,
                                       goal=intake.goal.__dict__ if intake.goal else None))
                       + "\n"); glog.flush()
            chat.guide(0.0, h, None, "goal")
            if reply:
                say(reply)
            asked = time.time()
        if not intake.done and time.time() - asked > GOAL_REASK_S:
            say(intake.again())
            asked = time.time()
        time.sleep(0.1)
    if intake.goal is not None:
        print(f"[goal] {intake.goal.words()} (said: {intake.goal.said!r})", flush=True)
    return intake


def main():
    # Signs carry any script (Chinese, Tamil, ...): never crash printing them to a console or
    # a log file in a narrow Windows codepage.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, record.py folder, rtsp/http URL, or webcam index")
    ap.add_argument("--calib", help="calibration .npz from calibrate.py")
    ap.add_argument("--hfov", type=float, default=100.0, help="horizontal FOV if no calib")
    ap.add_argument("--imu", help="IMU CSV (t,yaw_deg or t,gyro_z)")
    ap.add_argument("--imu-offset", type=float, default=0.0, help="seconds added to IMU timestamps")
    ap.add_argument("--gyro-sign", type=float, default=1.0)
    ap.add_argument("--udp-imu", type=int, help="port for live IMU JSON packets")
    ap.add_argument("--speak-to", metavar="PHONE[:PORT]",
                    help="send sentences to the phone app (port 9002) instead of local TTS")
    ap.add_argument("--no-reconnect", action="store_true",
                    help="live source: stop when the stream ends instead of waiting for it again")
    ap.add_argument("--imu-from", metavar="PHONE[:PORT]",
                    help="head yaw from the glasses via the phone app (port 9003)")
    ap.add_argument("--fps", type=float, default=5.0, help="processing rate")
    ap.add_argument("--model", default="gemma4:e4b")
    ap.add_argument("--prompt", default=None,
                    help="reader prompt version (vlm.PROMPTS: v1..v5; default vlm.DEFAULT_PROMPT)")
    ap.add_argument("--think", action="store_true",
                    help="let Gemma reason before reading: ~5 points better arrows, ~10x slower "
                         "(~2.5 s a sign instead of ~0.25 s)")
    ap.add_argument("--ollama-host", default=None)
    ap.add_argument("--box-thr", type=float, default=0.30)
    ap.add_argument("--ready-q", type=float, default=0.5)
    ap.add_argument("--patience", type=float, default=0.3,
                    help="read a sign once its view stopped improving this long (s; was 0.6)")
    ap.add_argument("--lost-after", type=float, default=0.5,
                    help="read a sign this long after it left view (s; was 1.5). Lower is sooner, "
                         "from a slightly farther view: big directories may lose a line")
    ap.add_argument("--no-filter", action="store_true", help="send every track to the VLM (no OCR/CLIP check)")
    ap.add_argument("--arrow-model", default=None,
                    help="sign-sim arrow classifier (.onnx, its .json beside it): finds the arrows on "
                         "each read sign and re-decides each entry's arrow (arrows.py); 'auto' = "
                         "$SIGN_NAV_ARROW_MODEL or ../sign-sim. Off by default (spec section 4)")
    ap.add_argument("--arrow-detector", default=None,
                    help="with --arrow-model: find arrows with sign-sim's detector (.onnx + .json; "
                         "'auto' = $SIGN_NAV_ARROW_DETECTOR or ../sign-sim) instead of the shape rules")
    ap.add_argument("--arrow-unsure", choices=["gemma", "unclear"], default="gemma",
                    help="an entry's arrow found but not sure (or >--arrow-agree-deg from Gemma's): "
                         "keep Gemma's arrow, or say the arrow is unclear")
    ap.add_argument("--arrow-agree-deg", type=float, default=45.0,
                    help="the classifier replaces Gemma's arrow only within this angle (-1: always)")
    ap.add_argument("--arrow-override-none", action="store_true",
                    help="a confident arrow at the end of an entry's row replaces Gemma's 'none'")
    ap.add_argument("--no-arrow-recheck", action="store_true",
                    help="don't look at a read sign's unsettled arrows again as it gets closer "
                         "(arrows.Rechecker: OCR + finder on the bigger view)")
    ap.add_argument("--no-arrow-reask", action="store_true",
                    help="on a closer look, don't ask Gemma again about entries whose arrow the "
                         "classifier disagrees with (one extra Gemma read per such sign)")
    ap.add_argument("--no-clip", action="store_true", help="OCR only: no CLIP rescue of symbol-only signs")
    ap.add_argument("--no-fast-plates", action="store_true",
                    help="send simple door plates to Gemma too (default: plain OCR reads them, "
                         "plates.py)")
    ap.add_argument("--plate-views", type=int, default=2,
                    help="views in a row whose OCR must agree on a plate's room number")
    ap.add_argument("--plate-ocr-max", type=int, default=4,
                    help="signs OCR'd per frame for the plate check (~10 ms each)")
    ap.add_argument("--no-distractor-prompts", action="store_true",
                    help="detector prompt without distractor phrases (to compare recall)")
    ap.add_argument("--ocr-min-chars", type=int, default=2, help="letters/digits needed to keep a crop")
    ap.add_argument("--ocr-min-conf", type=float, default=0.6, help="OCR line confidence that counts")
    ap.add_argument("--clip-margin", type=float, default=0.0,
                    help="CLIP P(sign) - P(distractor) needed to rescue an OCR reject")
    ap.add_argument("--no-intersections", action="store_true", help="skip opening detection")
    ap.add_argument("--depth-model", help="ONNX depth model (default: download Depth Anything V2 small)")
    ap.add_argument("--depth-long-side", type=int, default=518, help="depth input size, multiple of 14")
    ap.add_argument("--depth-fps", type=float, default=None,
                    help="hallway detection rate (default: --fps); it runs in its own thread")
    ap.add_argument("--no-depth-thread", action="store_true",
                    help="run depth inside the sign loop, at its pace (the old behaviour)")
    ap.add_argument("--eye-height", type=float, default=1.6,
                    help="camera height above the floor (m): sets the scale of all distances")
    ap.add_argument("--hall-min", type=float, default=1.4,
                    help="gap width (m) from which a side opening is a hallway, not an entrance")
    ap.add_argument("--speak-entrances", action="store_true",
                    help="also speak doorways (always shown in the video and logged)")
    ap.add_argument("--legibility", default="legibility_calib.json",
                    help="calibration from legibility.calibrate: read a sign when its text is legible")
    ap.add_argument("--no-legibility", action="store_true",
                    help="old behaviour: read each sign at its best-quality view")
    ap.add_argument("--debug-dir", default="runs/debug_out")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out-video", help="write an annotated video (scene + chat log), e.g. annotated.mp4")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--crop-context", type=float, default=None,
                    help="context kept around each sign crop, in crop heights per side (default "
                         "0.06). Experimental: 0.5 cost 5 goals on SiGNgapore E4, since "
                         "neighbouring signs' arrows get pulled in")
    ap.add_argument("--goal", help="skip asking: room or place to guide to (any numbering: "
                                   "014-190, A140, C2.15, 1200, a name). Without it, once "
                                   "everything is loaded the user is asked where they want to go")
    ap.add_argument("--rule", help="optional building numbering override (config/buildings/<name>)")
    ap.add_argument("--no-memory", action="store_true",
                    help="don't keep the step-2 memory of the walk (junction sentences from signs, "
                         "'where am I' / 'what's here' / 'which way did the sign say')")
    ap.add_argument("--announce", choices=("goal", "all"), default=None,
                    help="goal (default): guidance only, asking for the goal unless --goal; "
                         "all: read every sign, no goal")
    ap.add_argument("--commands", action="store_true",
                    help="type what the user would say on the PC (\"read it\", \"repeat\", "
                         "\"I usually go left\", ...), one line each")
    a = ap.parse_args()
    if a.announce is None:
        a.announce = "goal"

    if a.crop_context is not None:
        from signnav import rectify
        rectify.CONTEXT = a.crop_context
    from signnav.detector import DISTRACTORS, SignDetector   # heavy imports after arg parsing
    from signnav.vlm import SignReader
    from signnav.intersection import DepthEstimator, IntersectionWatcher, PlaceTracker, resolve_model
    from signnav.annotate import ChatLog, VideoOut, draw_scene

    from signnav.live import PhoneSpeaker, TcpImu, parse_addr
    imu = (ImuTrack(a.imu, a.imu_offset, a.gyro_sign) if a.imu else
           UdpImu(a.udp_imu) if a.udp_imu else
           TcpImu(parse_addr(a.imu_from, 9003), a.gyro_sign) if a.imu_from else
           RecordedImu(a.source, a.gyro_sign) if is_recording(a.source) else None)
    camera = Camera(a.calib, a.hfov)
    detector = SignDetector(box_thr=a.box_thr,
                            distractors=() if a.no_distractor_prompts else DISTRACTORS)
    sign_filter = None
    if not a.no_filter:
        from signnav.signfilter import ClipCheck, OcrCheck, SignFilter
        sign_filter = SignFilter(OcrCheck(a.ocr_min_conf, a.ocr_min_chars),
                                 None if a.no_clip else ClipCheck(margin=a.clip_margin,
                                                                  device=detector.device))
    plate_reader = None
    if not a.no_fast_plates:
        from signnav.plates import PlateReader
        from signnav.signfilter import ocr_engine as _ocr_engine
        plate_reader = PlateReader(views=a.plate_views)
        plate_engine = sign_filter.ocr.engine if sign_filter else _ocr_engine()
        plate_stats = dict(plate_views_ocrd=0, plates_read_by_ocr=0, plate_ocr_ms=0.0)
    arrow_clf = arrow_engine = rechecker = arrow_det = None
    agree_deg = None if a.arrow_agree_deg < 0 else a.arrow_agree_deg
    if a.arrow_model:
        from signnav import arrows
        path = arrows.default_model_path() if a.arrow_model == "auto" else a.arrow_model
        if not path:
            ap.error("--arrow-model auto: no model found ($SIGN_NAV_ARROW_MODEL or ../sign-sim)")
        arrow_clf = arrows.ArrowClassifier(path)
        if a.arrow_detector:
            dpath = arrows.default_detector_path() if a.arrow_detector == "auto" else a.arrow_detector
            if not dpath:
                ap.error("--arrow-detector auto: no detector found ($SIGN_NAV_ARROW_DETECTOR or ../sign-sim)")
            arrow_det = arrows.ArrowDetector(dpath)
            print(f"[arrows] finder: {arrow_det.name} (detector)")
        arrow_engine = sign_filter.ocr.engine if sign_filter else None
        arrow_stats = dict(arrow_signs=0, arrow_entries_changed=0, arrow_entries_unclear=0,
                           arrow_ms=0.0, arrow_rechecks=0, arrow_recheck_upgrades=0,
                           arrow_recheck_ms=0.0, arrow_reasks=0, arrow_reask_upgrades=0)
        rechecker = None if a.no_arrow_recheck else arrows.Rechecker(reask=not a.no_arrow_reask)
        print(f"[arrows] {arrow_clf.name}: unsure -> {a.arrow_unsure}, agree within "
              f"{a.arrow_agree_deg:g} deg, override none {a.arrow_override_none}")
    reader = SignReader(a.model, a.ollama_host, think=a.think,
                        **({"prompt": a.prompt} if a.prompt else {}))
    reader.warm_up()
    legibility = None
    if not a.no_legibility:
        if os.path.exists(a.legibility):
            from signnav.legibility.measure import measure
            from signnav.legibility.model import LegibilityModel
            from signnav.legibility.trigger import READ, ReadTrigger, cross_check
            from signnav.signfilter import ocr_engine
            legibility = LegibilityModel.load(a.legibility)
            legibility_engine = ocr_engine()
            triggers = {}
            print(f"[legibility] {a.legibility}: thresholds "
                  + ", ".join(f"{b.angle:.0f} deg {b.h_star:.0f} px" for b in legibility.bins))
        else:
            print(f"[legibility] {a.legibility} not found: reading each sign at its best view instead")
    tracker = Tracker(ready_q=a.ready_q, patience=a.patience, lost_after=a.lost_after,
                      auto_ready=legibility is None)
    heading = Heading()
    speaker = Announcer(enabled=not a.no_tts,
                        remote=PhoneSpeaker(parse_addr(a.speak_to, 9002)) if a.speak_to else None)
    guide, commands_in = None, None
    from signnav.commands import SpeechEvents
    speech_events = SpeechEvents()
    if a.commands or (a.announce == "goal" and not a.goal and speaker.remote is None):
        commands_in = queue.Queue()      # typed on the PC: what the user would say

        def _stdin():
            for line in sys.stdin:
                if line.strip():
                    commands_in.put(line.strip())
            commands_in.put(None)        # stdin closed
        threading.Thread(target=_stdin, daemon=True).start()
        if a.commands:
            print("[guide] type what the user says, one line each (\"read it\", \"repeat\", ...)")
    watcher = None if a.no_intersections else IntersectionWatcher(
        DepthEstimator(resolve_model(a.depth_model), long_side=a.depth_long_side),
        PlaceTracker(hall_min=a.hall_min), eye_height=a.eye_height,
        speak_entrances=a.speak_entrances)
    pool = ThreadPoolExecutor(max_workers=1)   # VLM never blocks the camera loop
    pending = {}
    os.makedirs(a.debug_dir, exist_ok=True)
    log = open(os.path.join(a.debug_dir, "reads.jsonl"), "a")
    ilog = open(os.path.join(a.debug_dir, "intersections.jsonl"), "a")
    flog = open(os.path.join(a.debug_dir, "filter.jsonl"), "a")
    glog = open(os.path.join(a.debug_dir, "guide.jsonl"), "a")   # inputs and what they did
    llog = open(os.path.join(a.debug_dir, "legibility.jsonl"), "a")
    rlog = open(os.path.join(a.debug_dir, "arrow_rechecks.jsonl"), "a")   # closer looks (arrows.Rechecker)
    rejected_dir = os.path.join(a.debug_dir, "rejected")
    os.makedirs(rejected_dir, exist_ok=True)
    sent_to_vlm = 0

    chat = ChatLog()
    video = VideoOut(a.out_video, a.fps) if a.out_video else None
    flash_until, flash = -1.0, None

    # Everything is loaded: ask where the user wants to go, then start the camera loop.
    names = ()
    if a.announce == "goal" and not a.goal:
        intake = ask_goal(speaker, commands_in, glog, chat)
        if intake.goal is None:
            a.announce = "all"
        else:
            a.goal, names = intake.goal.text, intake.goal.aliases
    if a.announce == "goal":
        from signnav.guide import Guide, Read
        guide = Guide(a.goal, rule_override=a.rule, names=names)
        print(f"[guide] goal {guide.target.describe()} (rule {guide.rule.name})")
    else:
        print("[guide] no goal: reading every sign")

    def guide_say(d, heard=None):
        """Speak, log and show a guide decision that isn't about one sign read."""
        glog.write(json.dumps(dict(d.log(), heard=heard)) + "\n"); glog.flush()
        if not d.reason.startswith("overheard"):   # ignored chatter: logged, not shown
            chat.guide(d.t, heard, d.text, d.kind)
        if d.text:
            speaker.say(d.text, dedupe=False)

    walk_mem, mem_said, junction_speech = None, set(), None
    if guide is not None and not a.no_memory:
        from signnav import narrate
        from signnav.memory import Memory
        walk_mem = Memory()            # step 2 (docs/step2-memory.md)
        guide.memory = walk_mem
        junction_speech = narrate.JunctionSpeech()

    def memory_read(tr, t, entries, rel, mount, ocr_text, guide_spoke=False):
        """A delivered sign -> the walk's memory; says a wrong-way hint once per corridor, and
        a junction's late hint unless the guide just spoke this sign about the goal (it would
        say the same thing twice)."""
        if walk_mem is None or not entries:
            return
        from signnav import narrate
        from signnav.memory import entries_from_read
        signs, rooms = entries_from_read(entries, rel, mount, guide.target, guide.rule,
                                         ocr_text or None, guide.context)
        if signs:
            walk_mem.sign(t, signs, sign_id=tr.id)
            late = junction_speech.after_sign(walk_mem, t, guide._goal_words(),
                                              guide.goal_building(), guide.detail)
            if guide_spoke:
                junction_speech.close()
            elif late:                    # the junction's hint, clear only now
                speaker.say(late, dedupe=False, kind="place")
        for text, value in rooms:
            walk_mem.room(t, text, value, "right" if rel >= 0 else "left")
        if rooms and walk_mem.cur_edge not in mem_said:
            hint = narrate.wrong_way(walk_mem, guide.goal_value(), guide._goal_words())
            if hint:
                mem_said.add(walk_mem.cur_edge)
                speaker.say(hint, dedupe=False)

    if guide is not None:
        guide_say(guide.start(0.0))

    def handle_read(fut, job, t):
        if job.get("reask"):
            return reask_result(fut, job, t)
        tr, info, ocr_text = job["track"], job["info"], job["ocr"]
        try:
            entries, raw = fut.result()
        except Exception as e:  # noqa: BLE001
            print(f"[vlm] error on track {tr.id}: {e}")
            chat.sign_result(tr, t, None, [], None, error=e)
            if legibility is not None:
                triggers[tr.id].read_result(False)
            return
        print(f"[vlm] track {tr.id}: read in {time.time() - job['sent']:.1f} s "
              f"({len(entries)} entries)", flush=True)
        found = None
        if arrow_clf is not None and entries:
            entries, found = check_arrows(tr, job, entries)
        confirmed, outcome = True, None
        if legibility is not None:
            # Same check as the simulation: the returned printed text must be backed by OCR on
            # the same view. Unconfirmed reads aren't spoken; the trigger raises this sign's
            # threshold and reads again closer (or gives up after two).
            confirmed = cross_check(entries, ocr_text)
            outcome = triggers[tr.id].read_result(confirmed).action
        deliver(tr, t, entries, info, ocr_text, raw, "vlm", confirmed, outcome, found)

    def check_arrows(tr, job, entries):
        """Find the sign's arrows on the crop Gemma read and re-decide each entry's arrow
        (arrows.apply; docs/arrow-classifier-integration.md)."""
        nonlocal arrow_engine
        from signnav import arrows
        from signnav.signfilter import ocr_engine, ocr_lines
        t0 = time.perf_counter()
        lines = job.get("ocr_lines")
        if lines is None:                          # no filter pass on this crop: OCR it now
            arrow_engine = arrow_engine or ocr_engine()
            lines = ocr_lines(arrow_engine, job["crop"])
        new, found = arrows.apply(job["crop"], entries, lines, arrow_clf, a.arrow_unsure,
                                  a.arrow_override_none,
                                  agree_deg, arrow_det)
        ms = 1000 * (time.perf_counter() - t0)
        changed = [e for e in new if e["arrow"] != e["arrow_gemma"]]
        arrow_stats["arrow_signs"] += 1
        arrow_stats["arrow_entries_changed"] += len(changed)
        arrow_stats["arrow_entries_unclear"] += sum(e["arrow"] == arrows.UNCLEAR for e in new)
        arrow_stats["arrow_ms"] += ms
        for e in changed:
            print(f"[arrows] track {tr.id}: {e['text']!r} {e['arrow_gemma']} -> {e['arrow']} "
                  f"({e['arrow_source']}, {e.get('arrow_rule')}, p={e.get('arrow_prob')})", flush=True)
        if rechecker is not None:
            rechecker.add(tr.id, entries, new, job["info"]["height_px"])
        return new, dict(ms=round(ms, 1), arrows=[x.as_dict() for x in found])

    def _log_look(kind, tid, t, h_before, h, ms, changed, found, decided):
        rlog.write(json.dumps(dict(kind=kind, track=tid, t=t, h_before=round(h_before, 1),
                                   h=round(h, 1), ms=round(ms, 1), changed=changed,
                                   arrows=[x.as_dict() for x in found],
                                   entries=[{k: e.get(k) for k in ("text", "arrow", "arrow_gemma",
                                                                   "arrow_source", "arrow_rule",
                                                                   "arrow_prob")} for e in decided]))
                   + "\n")
        rlog.flush()

    def _deliver_upgrades(kind, tr, t, info, changed, entries, lines, raw, ms, found):
        for i in changed:
            print(f"[arrows] track {tr.id} {kind}: {entries[i]['text']!r} -> {entries[i]['arrow']} "
                  f"(p={entries[i].get('arrow_prob')})", flush=True)
        ocr_text = " | ".join(f"{x} ({c:.2f})" for x, c, *_ in lines)
        deliver(tr, t, entries, info, ocr_text, raw, kind,
                found=dict(ms=round(ms, 1), arrows=[x.as_dict() for x in found]),
                update=[entries[i] for i in changed])

    def recheck_arrows(frame):
        """One read sign in view whose arrows weren't settled, now seen bigger (arrows.Rechecker):
        find its arrows on this view and deliver entries that became sure; for conflicts, send
        this view to Gemma once more (handled in reask_result)."""
        nonlocal arrow_engine
        from signnav import arrows
        from signnav.signfilter import ocr_engine, ocr_lines
        seen = {tr.id: tr for tr in tracker.tracks if tr.last_t == frame.t and tr.last_crop is not None}
        tid = rechecker.due({i: tr.last_info["height_px"] for i, tr in seen.items()})
        rechecker.forget({tr.id for tr in tracker.tracks})
        if tid is None:
            return
        tr, h = seen[tid], tr_h(seen[tid])
        h_before = rechecker.pending[tid].height
        t0 = time.perf_counter()
        arrow_engine = arrow_engine or ocr_engine()
        lines = ocr_lines(arrow_engine, tr.last_crop)
        if rechecker.wants_finder(tid):
            new, found = arrows.apply(tr.last_crop, rechecker.gemma_entries(tid), lines, arrow_clf,
                                      a.arrow_unsure, a.arrow_override_none, agree_deg, arrow_det)
            changed, entries = rechecker.update(tid, new, h)
            ms = 1000 * (time.perf_counter() - t0)
            arrow_stats["arrow_rechecks"] += 1
            arrow_stats["arrow_recheck_ms"] += ms
            _log_look("finder", tid, frame.t, h_before, h, ms, changed, found, new)
            if changed:
                arrow_stats["arrow_recheck_upgrades"] += len(changed)
                _deliver_upgrades("arrow-recheck", tr, frame.t, tr.last_info, changed, entries,
                                  lines, None, ms, found)
        else:
            rechecker.looked(tid, h)
        if tid in rechecker.pending and rechecker.wants_reask(tid):
            rechecker.reask_sent(tid)
            crop = tr.last_crop.copy()
            arrow_stats["arrow_reasks"] += 1
            print(f"[arrows] track {tid}: arrows disagree with Gemma's; asking Gemma again on a "
                  f"view {h / h_before:.1f}x bigger", flush=True)
            pending[pool.submit(reader, crop)] = {
                "track": tr, "info": tr.last_info, "ocr": "", "sent": time.time(), "crop": crop,
                "ocr_lines": lines, "reask": True, "h_before": h_before}

    def tr_h(tr):
        return float(tr.last_info["height_px"])

    def reask_result(fut, job, t):
        """Gemma's second read of a closer view of a sign with conflicting arrows."""
        from signnav import arrows
        tr = job["track"]
        try:
            entries, raw = fut.result()
        except Exception as e:  # noqa: BLE001
            print(f"[vlm] error on track {tr.id} (asked again): {e}")
            rechecker.resolve(tr.id, [])
            return
        t0 = time.perf_counter()
        new, found = arrows.apply(job["crop"], entries, job["ocr_lines"], arrow_clf, a.arrow_unsure,
                                  a.arrow_override_none, agree_deg, arrow_det)
        changed, final = rechecker.resolve(tr.id, new)
        ms = 1000 * (time.perf_counter() - t0)
        print(f"[vlm] track {tr.id}: asked again, read in {time.time() - job['sent']:.1f} s; "
              f"{len(changed)} arrow(s) settled", flush=True)
        _log_look("gemma", tr.id, t, job["h_before"], tr_h(tr), ms, changed, found, new)
        if changed:
            arrow_stats["arrow_reask_upgrades"] += len(changed)
            _deliver_upgrades("arrow-reask", tr, t, job["info"], changed, final, job["ocr_lines"],
                              raw, ms, found)

    def deliver(tr, t, entries, info, ocr_text, raw, source, confirmed=True, outcome=None,
                found=None, update=None):
        """A sign's read (Gemma's, or plain OCR's for a door plate) -> guide, speech, logs.
        `update`: the entries a closer look settled (the sign was delivered before)."""
        mount = mounting(info["theta"], info["frontality"])
        rel = heading.relative(tr.last_theta, tr.last_yaw)   # where it is NOW-ish
        sentence = describe(entries, rel, mount)
        if update:
            sentence = "Update: " + describe(update, rel, mount)
        decision = None
        if guide is not None and confirmed and entries:
            decision = guide.on_read(Read(tr.id, entries, t, rel, mount, ocr_text or None,
                                          heading.value, update=bool(update)))
            sentence = decision.text
            memory_read(tr, t, update or entries, rel, mount, ocr_text,
                        guide_spoke=bool(decision.text) and decision.match is not None)
        said = sentence if confirmed else None
        log.write(json.dumps(dict(track=tr.id, t=t, source=source, entries=entries, raw=raw,
                                  mount=mount, rel=rel, q=tr.best_q, info=info,
                                  attempt=tr.attempts, confirmed=confirmed, outcome=outcome,
                                  said=said, goal=a.goal, arrows=found,
                                  guide=decision.log() if decision else None)) + "\n"); log.flush()
        chat.sign_result(tr, t, said, entries, mount, confirmed=confirmed,
                         decision=decision.kind if decision else None)
        if sentence and confirmed:
            speaker.say(sentence, dedupe=decision is None)

    def submit(tr, t, crop=None, info=None, ocr_text=""):
        """Filter, then read. `crop` defaults to the track's best view (no legibility)."""
        nonlocal sent_to_vlm
        crop = tr.best_crop if crop is None else crop
        info = tr.best_info if info is None else info
        check = None
        if sign_filter:
            keep, reason, ocr_text_f = sign_filter(crop)
            check = dict(keep=keep, reason=reason, ocr=ocr_text_f)
            flog.write(json.dumps(dict(track=tr.id, t=t, attempt=tr.attempts, q=tr.best_q,
                                       ms=round(sign_filter.last_ms, 1), **check)) + "\n")
            flog.flush()
            if not keep:
                name = re.sub(r"[^0-9A-Za-z.+-]+", "_", reason)   # also safe on Windows
                cv2.imwrite(os.path.join(rejected_dir, f"track{tr.id:04d}_a{tr.attempts}_{name}.jpg"),
                            crop)
                tracker.reject(tr, reason)
                chat.sign_filtered(tr, t, reason, ocr_text_f)
                if legibility is not None:
                    triggers[tr.id].read_result(False)   # not a sign (yet): counts as a failed read
                return
        sent_to_vlm += 1
        pending[pool.submit(reader, crop)] = {
            "track": tr, "info": info, "ocr": ocr_text, "sent": time.time(), "crop": crop,
            # the filter's OCR lines, with boxes, of this very crop: the arrow finder's input
            "ocr_lines": sign_filter.ocr.last_lines if sign_filter else None}
        cv2.imwrite(os.path.join(a.debug_dir, f"track{tr.id:04d}.jpg"), crop)
        chat.sign_pending(tr, t, check["reason"] if check else None)

    def read_plates(frame):
        """OCR the current view of signs in sight (not already with Gemma); a simple door plate
        whose room number agrees on --plate-views views is read here and never sent to Gemma
        (plates.py)."""
        cands = [tr for tr in tracker.tracks if tr.last_t == frame.t and tr.hits >= 2
                 and not tr.submitted and tr.id not in plate_reader.done]
        cands.sort(key=lambda tr: -tr.best_q)
        for tr in cands[:a.plate_ocr_max]:
            t0 = time.perf_counter()
            r = plate_engine(tr.last_crop, use_det=True, use_cls=False, use_rec=True)
            plate_stats["plate_ocr_ms"] += 1000 * (time.perf_counter() - t0)
            plate_stats["plate_views_ocrd"] += 1
            lines = list(zip(r.txts or (), r.scores or ()))
            plate = plate_reader.update(tr.id, lines, truncated=bool(tr.last_info["truncated"]))
            if plate is None:
                continue
            plate_stats["plates_read_by_ocr"] += 1
            tr.submitted, tr.plate_read = True, True     # the tracker won't hand it to Gemma
            print(f"[plate] track {tr.id}: {plate.room}"
                  + (f" ({', '.join(plate.names)})" if plate.names else "") + " read by OCR",
                  flush=True)
            cv2.imwrite(os.path.join(a.debug_dir, f"track{tr.id:04d}.jpg"), tr.last_crop)
            chat.sign_pending(tr, frame.t, "door plate, read by OCR")
            deliver(tr, frame.t, plate.entries, tr.last_info, plate.text, plate.text, "ocr-plate")
        plate_reader.forget({tr.id for tr in tracker.tracks})

    def handle_depth(f, head, res, said):
        """Log, speak and show one depth result (main thread only)."""
        nonlocal flash_until, flash
        if res is not None:
            ilog.write(json.dumps(dict(t=f.t, yaw=f.yaw_deg, heading=head,
                                       said=[x for x, _ in said], **res)) + "\n")
            ilog.flush()
        for sentence, event in said:
            kind = event["kind"]
            if walk_mem is not None:
                walk_mem.place(f.t, {"open_ahead": "open_area"}.get(kind, kind), event.get("side"))
                if kind == "hallway" and event.get("side") in ("left", "right") and sentence:
                    # earcon instead of "Hallway left."; the signs' hint now or when it's clear
                    earcon, sentence = junction_speech.at_junction(
                        walk_mem, f.t, event["side"], guide._goal_words(),
                        guide.goal_building(), guide.detail)
                    speaker.earcon(earcon)
            cv2.imwrite(os.path.join(a.debug_dir, f"{kind}_{f.t:07.1f}s.jpg"), f.image)
            if sentence:
                speaker.say(sentence, dedupe=False, kind="place")   # each place is announced once
            chat.place(f.t, event, spoken=bool(sentence))
            flash_until, flash = f.t + 1.0, event["sentence"].rstrip(".").upper()

    from signnav.pipeline import DepthThread, FrameHub
    depth_fps = a.depth_fps or a.fps
    threaded = watcher is not None and not a.no_depth_thread
    live = not (os.path.isfile(str(a.source)) or is_recording(a.source))
    frames = video_frames(a.source, camera, imu, max(a.fps, depth_fps) if threaded else a.fps,
                          reconnect=not a.no_reconnect)
    depth_thread, depth_backlog = None, []
    depth_shown = {"ok": False, "reason": "waiting for the first result"}
    if threaded:
        hub = FrameHub(frames, live, a.fps, depth_fps)
        sign_frames = iter(hub.consumers[0])
        depth_thread = DepthThread(watcher, iter(hub.consumers[1]))
        print(f"[depth] own thread at up to {depth_fps:g} frames/s "
              f"({'newest frame' if live else 'every frame, in order'})")
    else:
        sign_frames = frames

    def collect_depth(upto):
        """Handle depth results up to time `upto` (the sign loop's frame), so the video and
        chat log stay in step; on a live source that's whatever has arrived."""
        nonlocal depth_shown
        depth_backlog.extend(depth_thread.drain())
        while depth_backlog and (live or depth_backlog[0][0].t <= upto + 1e-6):
            item = depth_backlog.pop(0)
            handle_depth(*item)
            depth_shown = item[2]

    frame = None
    for frame in sign_frames:
        heading.update(frame.yaw_deg, frame.t)
        if walk_mem is not None and frame.yaw_deg is not None:
            walk_mem.heading(frame.t, heading.value)
        t0 = time.time()
        if depth_thread:
            collect_depth(frame.t)
        elif watcher:
            res, said = watcher(frame, heading)
            handle_depth(frame, heading.value, res, said)
            depth_shown = res
        dets = detector(frame.image)
        for tr in tracker.update(frame, dets):
            submit(tr, frame.t)
        if plate_reader is not None:
            read_plates(frame)
        if rechecker is not None:
            recheck_arrows(frame)
        if legibility is not None:
            for tr in tracker.tracks:
                if tr.last_t != frame.t or getattr(tr, "plate_read", False):
                    continue                      # not seen in this frame / plate read by OCR
                m = measure(tr.last_crop, tr.last_info, legibility_engine)
                trig = triggers.setdefault(tr.id, ReadTrigger(legibility))
                d = trig.update(m)
                tr.legibility = _legibility_label(m, d, legibility)
                llog.write(json.dumps(dict(m.to_dict(), t=frame.t, track=tr.id, action=d.action,
                                           scale_needed=d.scale_needed, reason=d.reason)) + "\n")
                if d.action == READ:
                    tr.submitted, tr.attempts = True, tr.attempts + 1
                    submit(tr, frame.t, tr.last_crop, tr.last_info, m.ocr_text)
            llog.flush()

        for fut in [f for f in pending if f.done()]:
            handle_read(fut, pending.pop(fut), frame.t)
        while commands_in is not None and not commands_in.empty():
            heard = commands_in.get()
            if heard is not None and guide is not None:
                guide_say(guide.hear(heard, frame.t), heard)
        if speaker.remote is not None:   # the user's speech / gestures / button from the phone
            for ev in speaker.remote.drain_events():
                if guide is None:
                    if str(ev.get("partial", "")).lower() == "true":
                        continue
                    glog.write(json.dumps(dict(ev, decision="no goal")) + "\n"); glog.flush()
                    continue
                if ev["event"] == "speech":
                    heard = speech_events.text(ev)   # partial results: commands act early
                    if heard is not None:
                        guide_say(guide.hear(heard, frame.t, overheard=True), heard)
                else:
                    from signnav.commands import from_gesture
                    guide_say(guide.on_command(from_gesture(ev["event"], ev.get("direction")),
                                               frame.t), f"[{ev['event']}]")

        if a.show or video:
            info = f"t={frame.t:6.1f}s  {1000*(time.time()-t0):.0f}ms/frame  reading={len(pending)}"
            if frame.yaw_deg is not None:
                info += f"  yaw={frame.yaw_deg:+.0f} heading={heading.value:+.0f}"
            if depth_thread:
                fps_d, ms_d = depth_thread.rate()
                info += f"  depth {fps_d:.1f}/s"
            if watcher and depth_shown is None:
                info += "  depth paused: head turned"
            elif watcher and not depth_shown.get("ok", True):
                info += f"  depth: {depth_shown['reason']}"
            scene = draw_scene(frame.image, tracker.tracks, depth_shown if watcher else None,
                               frame.t, info, flash if frame.t <= flash_until else None)
            vis = video.compose(scene, chat) if video else scene
            if video:
                video.write(vis)
            if a.show:
                s = min(1.0, 1600 / vis.shape[1])
                cv2.imshow("signs", cv2.resize(vis, None, fx=s, fy=s) if s < 1 else vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    if depth_thread:
                        hub.stop()
                    break

    if depth_thread:      # results for frames after the sign loop's last one
        depth_thread.join(timeout=30)
        collect_depth(float("inf"))
        if hub.error:
            print(f"[frames] reader stopped: {hub.error}")
        fps_d, ms_d = depth_thread.rate()
        print(f"[depth] {depth_thread.n} frames, {fps_d:.1f}/s, {ms_d:.0f} ms each")

    for tr in tracker.flush():   # signs still in view when the stream ended (no legibility)
        submit(tr, frame.t if frame else 0.0)
    for fut, job in list(pending.items()):   # wait for outstanding reads
        handle_read(fut, job, frame.t if frame else 0.0)
    if video and frame is not None:   # hold the last frame so late reads are visible
        info = f"t={frame.t:6.1f}s  end of video"
        scene = draw_scene(frame.image, [], None, frame.t, info)
        for _ in range(int(3 * a.fps)):
            video.write(video.compose(scene, chat))
    if video:
        video.close()
    summary = dict(boxes_dropped_by_distractor_label=detector.dropped, sent_to_vlm=sent_to_vlm,
                   **({f"filter_{k}": v for k, v in sign_filter.stats.items()} if sign_filter else {}),
                   **({k: round(v, 1) for k, v in plate_stats.items()} if plate_reader else {}),
                   **({k: round(v, 1) for k, v in arrow_stats.items()} if arrow_clf else {}))
    with open(os.path.join(a.debug_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("[summary] " + "  ".join(f"{k}={v}" for k, v in summary.items()))
    if walk_mem is not None:
        with open(os.path.join(a.debug_dir, "memory.json"), "w", encoding="utf-8") as f:
            json.dump(dict(walk_mem.to_dict(), log=walk_mem.log), f, indent=1)
        print(f"[memory] {len(walk_mem.nodes)} nodes, {len(walk_mem.edges)} edges -> "
              f"{os.path.join(a.debug_dir, 'memory.json')}")
    if speaker.remote is not None:        # hand the last sentences to the phone
        deadline = time.time() + 5.0
        while speaker.remote.pending() and speaker.remote.connected.is_set() and time.time() < deadline:
            time.sleep(0.1)
        return
    while not speaker.q.empty():
        time.sleep(0.2)
    time.sleep(3.0)  # let the last sentence finish

if __name__ == "__main__":
    main()
