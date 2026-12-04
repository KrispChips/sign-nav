# Live demo: Ray-Ban Meta glasses → Android phone → PC

```
glasses ──Bluetooth (DAT)──> phone app (android/) ──Wi-Fi / Tailscale / USB──> PC: main.py
   ▲                              │  frames, head yaw                              │
   └── speech (phone TTS, played ─┘ <──────────── sentences to say ────────────────┘
       on the glasses over Bluetooth)
```

The phone app only relays: it streams the glasses' camera and head motion to the PC and
speaks what the PC sends back. All the work (Grounding DINO, Gemma, depth, OCR) runs on the PC.
The phone is the server for everything, so the PC only needs the phone's address and no
inbound firewall rules.

## Protocol

| what | where | format |
|---|---|---|
| frames | `http://<phone>:8080/frames.mjpg` | MJPEG (`multipart/x-mixed-replace`), newest frame only, `--source` |
| | `http://<phone>:8080/snapshot.jpg`, `http://<phone>:8080/` | one frame / a page to check it in a browser |
| speech | `tcp <phone>:9002`, PC → phone | one JSON line per sentence: `{"text": "...", "kind": "sign"\|"place", "t": <unix s>, "ttl_s": 10\|3}`, optionally `"earcon": "junction"` (played first; `text` may be empty) |
| user input | same `tcp <phone>:9002` link, phone → PC | one JSON line per input: `{"event": "speech", "text": "read it", "t": <unix s>, "partial": "true"|"false", "utt": "<n>"}` (voice: partial results while the user talks and the final one after a pause, same `utt`; a command in a partial (read / repeat / stop) is acted on at once and the rest of that utterance ignored), `{"event": "button"}` (the app's **Read it** button), `{"event": "select"}`, `{"event": "capture", "direction": "short_press"}`, `{"event": "nav", "direction": "left"}` (glasses gestures, DAT Inputs). Unknown events are ignored. |
| head yaw | `tcp <phone>:9003`, phone → PC | JSON lines, one per glasses motion sample (60/s, 30/s if the glasses refuse 60): `{"yaw_deg": <deg, + = turning right>, "t": <unix s>}` plus the raw sample: `"ts"` (sensor s), `"acc_v"` (acceleration along gravity minus gravity, + = up: the step signal), `"acc"`, `"gyro"`, `"mag"` `[x, y, z]`, `"quat"` `[w, x, y, z]` (SDK units). Readers ignore fields they don't know. |

Each MJPEG part also carries `X-Time: <unix s>`, the phone time the frame was decoded (same
clock as the yaw lines' `"t"`), so recordings line frames and motion up without the network delay.

Start-up: once everything is loaded (and the phone is connected), `main.py` asks "Where would
you like to go?". The user says a room number, a name ("Radiology", "Dr Tan's office") or both;
it is said back ("Room 214, Dr Tan's office. Is that right?") and guidance starts after "yes"
("no" asks again; "just read the signs" reads every sign, no goal). `--goal 214` skips the
question; `--announce all` reads every sign without asking.

User input: voice is recognised on the phone (Android speech
recognition, on-device when available, through the glasses' microphones over Bluetooth if
"Use the glasses' microphone" is ticked) and only the text is sent. Listening pauses while
the phone speaks. The PC decides what it means (`commands.py`, `guide.py`): "read it" /
"yes" reads the sign it just offered (or, with nothing offered, the newest sign it read; also
"can you read it", "what does that sign say"), "what was that" / "repeat" repeats the last
instruction, "I usually go left" is kept as the user's own route knowledge, "stop guiding"
ends. From the memory of the walk (docs/step2-memory.md; off with `--no-memory`): "where am
I", "what's here" (the ways out at this junction and what signs said about each), "which way
did the sign say" (with how long ago, and whether it's about the junction ahead), "more
detail" / "less detail" (Brief is the default). At a hallway, when signs clearly said which
way the goal is (at least two, more than any other way), the hallway sentence becomes e.g.
"Hallway left. Signs said 214, left."; `memory.json` in the debug folder holds the graph. Because listening is always on, speech the PC can't place (someone else talking) is
logged and ignored unless it has just asked a question. The Read it button and a glasses tap
(select) do the same as "read it"; capture repeats. Everything is logged in
`runs/debug_out/guide.jsonl`. Without the phone: type into `scripts/fake_phone.py` (a line is
speech, `!button` / `!select` / `!capture` / `!nav left` are buttons and gestures).

Speech: the phone speaks sentences in order and never interrupts one; a sentence still
waiting `ttl_s` seconds after it **arrived** is dropped (a hallway warning said late is worse
than none). Hallway / entrance / open-area sentences are `place` (3 s), sign reads are `sign` (10 s).
The PC holds sentences while the phone is unreachable and drops them once expired.

Yaw: from the glasses' IMU (DAT Motion, experimental): the gyroscope's rate about the
vertical (from the accelerometer), integrated. It drifts slowly; sign-nav only uses it
relative to its smoothed heading, to pause hallway detection while you glance sideways. If
turning your head right makes the number on the phone go **down**, tick "Invert yaw" in the
app (or pass `--gyro-sign -1` on the PC).

## 1. Build and install the phone app (once)

Needs Android Studio (or just a JDK 17+ and the Android SDK) on the PC, the phone in
developer mode with USB debugging, and the Meta AI app with **Developer Mode** on (Meta AI
app → Settings → your glasses → Developer Mode). Uses Meta's DAT SDK 1.0.1 from Maven Central
(no token needed).

Either install a ready-built APK (`app-debug.apk`): copy it to the phone and open it
(allow "install unknown apps" for your file manager), or with USB debugging on:
```powershell
adb install -r app-debug.apk
```
or build it yourself:
```powershell
cd C:\Users\krith\sign-nav\android
.\gradlew.bat :app:installDebug          # or open the android\ folder in Android Studio and Run
```

With Developer Mode, no app credentials are needed. Without it, register an app in the
Wearables Developer Center and put `mwdat_application_id=...` and `mwdat_client_token=...`
in `android\local.properties` (never commit them). Motion is experimental; if the app logs
"motion unavailable", enable Motion for the app in the Developer Center (streaming works
without it, just no yaw).

## 2. In the app

1. **Connect glasses (Meta AI app)**: registers this app with Meta AI (once).
2. **Start**: asks for the glasses camera permission the first time (in the Meta AI app),
   then starts the stream and the three servers. The status shows the stream size, decoded
   and sent frame rates, KB/s, yaw, the PC clients connected, and the phone's addresses.
3. **Test speech**: you should hear it in the glasses. If it plays on the phone speaker,
   make sure the glasses are the phone's active Bluetooth audio device.

Settings: video quality **High 720×1280** (default) or Medium 504×896; glasses stream fps;
frames sent to the PC per second (default 10) and JPEG quality (default 70). It keeps running
with the screen off (foreground service + notification).

## 3. On the PC

Check the stream first: open `http://<phone>:8080/` in a browser.

```powershell
sign-nav --source http://<phone>:8080/frames.mjpg --speak-to <phone>:9002 --imu-from <phone>:9003 --hfov 70 --out-video live.mp4 --show
```

`main.py` waits for the phone and reconnects if the stream or the links drop. Add `--no-tts`
only if you also want silence on the PC: with `--speak-to` the PC never speaks itself.

### Where `<phone>` comes from

- **Same Wi-Fi** (home): the phone's Wi-Fi address shown in the app (e.g. `192.168.1.23`).
- **Tailscale** (phone on campus, PC at home): the phone's Tailscale address (`100.x.y.z`,
  shown in the app on the `tun0` interface, or in the Tailscale app) or its Tailscale name.
  Install Tailscale on both and sign in with the same account. Frames go phone → home over
  the phone's upload: ~50-80 KB per 720p frame at quality 70, so 5 fps ≈ 2-3 Mbit/s
  (≈ 0.5-1 GB per 30-45 min on mobile data); lower "frames sent" or the JPEG quality if the
  upload is slow. Before leaving: PC sleep off, Ollama running, `main.py` started (it waits
  for the phone), or start it remotely (Chrome Remote Desktop / RDP over Tailscale).
- **USB cable** (when a network blocks phone↔PC traffic, e.g. some campus Wi-Fi):
  ```powershell
  adb forward tcp:8080 tcp:8080; adb forward tcp:9002 tcp:9002; adb forward tcp:9003 tcp:9003
  sign-nav --source http://localhost:8080/frames.mjpg --speak-to localhost:9002 --imu-from localhost:9003 --hfov 70
  ```

## Recording a walk (for replays)

`record.py` saves everything the phone sends, on one clock, into a folder that `main.py`
replays like a video (with the yaw): the step-2 memory is developed on these
(docs/step2-memory.md). Needs the phone app from 2026-12-03 or later (older ones send no
acceleration or frame times; `record.py` warns).

1. Install the new app on the phone (section 1), start it and the glasses stream as usual.
2. On the PC (same addresses as for `main.py`):
   ```powershell
   sign-nav-record --phone <phone> --note "research building, entrance to 014-190"
   ```
   The glasses say "Recording started." Every 5 s the PC prints frames/s, motion/s (should be
   ~60), yaw and the number of inputs. If motion stays at 0, see Troubleshooting (Motion).
3. Walk the route normally. **At each junction or turn, press Read it in the app or say
   "mark"**: the marks (logged with their times) make labelling the route afterwards easy.
   Turn your head as little or as much as you normally would.
4. Ctrl+C on the PC: the glasses say "Recording stopped." and a summary is printed.
   ```powershell
   sign-nav-record info dataecordings\<folder>                 # summary again
   sign-nav-record export dataecordings\<folder> --video check.mp4   # watch it, time + yaw drawn on
   sign-nav --source dataecordings\<folder> --hfov 70 --no-tts --out-video replay.mp4
   ```
Recordings are kept out of git (`data/recordings/`). It can run next to a live `sign-nav`.

With `adb forward` to `localhost`: a running Jupyter kernel can happen to hold 127.0.0.1:9002
or :9003 (its ports are random), and then the forward or the recorder talks to it instead.
Close the notebook, or use the phone's Tailscale address.

## Without the phone: the fake phone

`scripts/fake_phone.py` serves a video file the same way (MJPEG on :8080 with `X-Time`, prints the
sentences it receives on :9002, sends 60/s motion lines on :9003 with a simulated walking bob),
to test the PC side (also `record.py`):

```powershell
python scripts/fake_phone.py data/videos/walk.mp4
sign-nav --source http://localhost:8080/frames.mjpg --speak-to localhost:9002 --imu-from localhost:9003 --hfov 70 --show
```

## What changes compared with recorded videos

- **Resolution**: at most 720×1280 (Medium: 504×896) vs 1440×1920 recordings. Sign text is
  2-3x fewer pixels, so the legibility trigger waits until you're closer; that's correct
  behaviour, signs are just read later. Hallway detection barely changes (it uses a small
  depth map anyway).
- **Field of view**: the stream may be cropped differently from recordings: check `--hfov`
  (or calibrate with `calibrate.py` on the stream).
- **Head yaw is real now**: hallway detection pauses while your head is turned >25° from
  your walking direction, which removes the false events from looking around.
- **Latency**: Bluetooth + network add a fraction of a second; Gemma's few seconds per sign
  dominate.

## Troubleshooting

| symptom | check |
|---|---|
| browser can't open `http://<phone>:8080/` | same network? Tailscale on in both? campus Wi-Fi blocking device-to-device traffic → USB (`adb forward`) |
| app: "camera would not attach" / no frames | Meta AI app Developer Mode on; glasses connected and unfolded; camera permission granted (Start asks) |
| app: stream size shown but "decoded 0 fps" | the phone's HEVC decoder; send the app's log (logcat tag `SignNavLive`) |
| speech plays on the phone, not the glasses | glasses must be the phone's Bluetooth audio output |
| "motion unavailable" | enable Motion for the app in Wearables Developer Center; everything else works |
| yaw goes the wrong way | "Invert yaw" in the app, or `--gyro-sign -1` on the PC |
| `main.py` prints `[source] waiting for ...` forever | wrong address / port, or the app isn't started |
| app: "voice: unavailable" | no speech recognition service: install / enable Google speech services (Speech Recognition & Synthesis) |
| app: "voice: no microphone permission" | allow the microphone for the app (Android settings), then Stop / Start |
| voice not heard through the glasses | untick "Use the glasses' microphone" to use the phone's; some phones don't route recognition to Bluetooth |
| app: "input ... not sent: no PC connected" | `main.py` must run with `--speak-to <phone>:9002` |
