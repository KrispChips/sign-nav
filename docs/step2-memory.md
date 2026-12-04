# Step 2: a small topological memory of the walk (spec, draft for review)

Status: draft 2026-12-03, to be gone through with the user before any code.
Builds on step 1 (docs/step1-goal.md): goal, reading signs through the goal's shape, what gets
said, voice commands, logging of "noted, not spoken" items.

## Purpose

Step 1 speaks what helps reach the goal *at the moment a sign is read*. Step 2 remembers the
walk: where the junctions were, which way each corridor goes, and what the signs said about
each one, so that the information is still there **at the junction where it is needed**, and
room numbers seen along the way can say whether the goal is ahead or behind.

Problem statement: a blind or low-vision person wearing camera glasses walks into a building
with a destination in mind and no prior map. sign-nav reads directional and location signs,
builds a small graph online (junctions as nodes, walked corridors as edges, edges labelled
with sign content), and at each junction tells the user what it knows about each way out.
The user decides where to go.

## Scope

Demo: the user's research building, the route of `walk.mp4`, **one floor**, glasses camera
(720p stream) + glasses IMU (head yaw, steps), models on the PC as today.

Not now (future work, keep the design open for it):
- **Multiple floors**: lifts / stairs / escalators as a special edge joining per-floor graphs;
  after a floor change, re-anchor on the floor indicator or the first room number (its first
  digit is usually the floor). For now "via lift/stairs" on a sign is spoken as information
  only ("314: upstairs, via the lift").
- Reading posted building maps (directories, fire-evacuation plans) to seed the graph; also
  fixes the arrow detector's false map arrows (docs/arrow-classifier-integration.md sec. 7).
- In-stream high-resolution photos for small arrows (SDK support on Android unverified).
- Full handling of look-alike places (several hypotheses of where the user is).
- Running the models on the phone; battery budgets.

## Principles (from step 1, unchanged)

- **The user stays in charge.** The system ranks and *informs*; it never chooses the corridor.
  "The sign said 214 is to the left. There's a hallway on your left now." Not "turn left".
- The user's own knowledge counts at least as much: asked after the goal (step 1), kept as
  notes, and when a sign disagrees both are said.
- **Soft evidence.** A sign's arrow is a vote for an edge, not a fact (signs are stale or
  approximate). Each label keeps its count and confidence.
- **Quiet when unsure.** A wrong statement costs more than silence; "I don't know which way"
  is a valid answer.

## How the user walks

The user walks normally, head mostly straight (low or no vision: little looking around).
Consequences used below:
- Head heading is close to walking heading: the smoothed yaw (`direction.Heading`) is the
  walking heading, and large lasting yaw changes are real turns.
- The camera sees about +-35 deg ahead: overhead and blade signs ahead are seen well; wall
  signs and door plates beside the user only obliquely and briefly before passing them. They
  must be caught in passing; the system never asks the user to aim at a sign. At most it may
  offer: "There's a sign on your right; want me to try reading it?"
- Head turns still happen (toward sounds, voices, the cane), so yaw stays smoothed.

## Inputs

| input | source | status |
|---|---|---|
| frames | glasses stream, 720x1280 | live works |
| head yaw | glasses gyro (DAT Motion) -> phone -> PC, JSON lines ~30/s | live works |
| steps | glasses accelerometer -> phone -> PC | **new**: phone forwards vertical (gravity-aligned) acceleration in the same JSON line; the PC detects steps, so the raw signal is kept and the detector can be tuned on recordings |
| junctions, entrances, open areas | `intersection.py` (monocular depth, no training) | works on `walk.mp4` replays |
| signs | step 1 pipeline (detector, tracker, Gemma, plates OCR, room-ID parser) | works |
| sign facing, wall vs overhead | `rectify` plane normal, `direction.mounting()` | works |

**Recording.** No recording of the walk has yaw or acceleration yet (`walk.mp4` is the glasses'
own 1440x1920 video, Nov 2). Work item 0 adds a record mode to the live path (frames + yaw +
acceleration with timestamps), and the user re-walks the `walk.mp4` route once. Until then,
development runs on `walk.mp4` with yaw estimated from the video (camera rotation between
frames) and no steps.

## The graph

Kuipers' Spatial Semantic Hierarchy in its simplest hybrid form: places and paths, with local
metric annotations (directions at each place, rough lengths) instead of a global geometric map.

**Nodes**
- `junction`: where `intersection.py` reports a hallway, or where the user turns (a lasting
  yaw change snapped to 90 deg).
- `open_area`: a lobby / atrium / concourse as one node with several exits; no junctions
  inside it.
- `place`: something with a name or number: a room plate, a location sign ("Rotunda"), an
  entrance. Attached to the edge it was seen on (with its side, left/right, and position
  along it) or to a node.
- `start`: where the goal was set.

**Edges** (a walked corridor, or a corridor seen leaving a junction but not yet walked)
- `heading`: in the map frame, snapped to the building's axes (below).
- `length`: steps (and time) when walked; none when only seen.
- `walked`: yes / seen only.
- `labels`: what signs said leads along it, each `{text, parsed room id or range, votes,
  confidence, seen at (times), source sign}`.
- `rooms`: room numbers read along it in order, with sides; their trend (rising / falling)
  and the interval they span ("200-250"), from which "is the goal along here?" is checked.

**Map frame and heading snapping ("Manhattan world").** The first straight corridor walked
sets the building's axes. Edge headings, turns and arrow directions are snapped to 90 deg
(45 deg allowed only when the measured angle is clearly diagonal). Each snapped turn also
re-zeros yaw drift. Every recognised place (a plate or location sign seen before) is a
re-anchor point.

**Sign to edge.** A sign's arrow is first expressed **in the sign's frame** (up on a wall sign =
straight ahead; overhead signs as `direction.mounting()` maps them), then rotated into the
map frame with the sign's facing (rectify) and the user's heading at that moment, snapped to
the axes, and attached as a vote to the matching edge leaving the *next* junction ahead (or
the current one, if the user is at it). An arrow that matches no edge yet is kept on the
node as "expected exit" until depth reports a hallway that way.

**Revisits.** Kept simple for the demo: a place sign or the same run of room plates seen again
= the same place; a turn-around (yaw ~180 deg) on an edge means walking it backwards.

## What gets said (decided with the user 2026-12-03)

Ideas from PathFinder, NavGraph and related studies (citations still to be verified), fitted to
"inform, don't decide". Rules:
- **Speak only when it changes what the user does.** One sentence, about 8 words or fewer.
- **Information, credited to its source, never orders**: "Sign said 214, left", not "turn left".
- **Push little, let the user pull the rest** by voice.
- **One warning per junction, never repeated** (user 2026-12-04). A goal sign read mid-corridor
  says "at the next junction" (people turn early when told a direction just before a junction).
  At a hallway junction the **junction earcon replaces the spoken "Hallway left."** warning, right
  away; the signs' hint ("Signs said 214, left.") follows once, as soon as it clears the margin
  rule: at the junction, or from a sign read up to 4 s later while still at that junction. No
  hint if the guide's own sentence for that sign already said it. (Chosen over holding the
  junction message ~1 s for late signs: that delays every warning. On walk.mp4 neither helps:
  the T's only sign before the turn voted the wrong way, 1 vote, so silence was right.)
- **Silence is unambiguous**: short earcons (below), so quiet never looks like a crash.
- **No distances in Brief mode** until step counts and depth are measured to be reliable.
- **Brief mode by default**; Detailed on request ("more detail" / "less detail").

Pushed:

| event | Brief (default) | Detailed adds |
|---|---|---|
| goal-relevant sign read mid-corridor | "Sign: 214, left, at the next junction." | when / where it was seen |
| junction, something known | junction earcon + "Signs said 214, left." (now, or up to 4 s later) | "Hallway left." first; the other ways: "Straight: 300s. Right: nothing known." |
| junction, nothing known | junction earcon only | "Hallway left. No signs about 214 yet." |
| room numbers say wrong way | "Rooms going down. 214 is behind you." | "Last rooms: 220, 218, 216." |
| relevant room passed | "Room 212. 214 is close." | its side |
| arrival | earcon + "You've arrived: 214, on your right." | - |
| user turns before the junction depth sees ahead | "Hallway is a few steps ahead." | - |
| read taking > ~1.5 s / unsure | "working" earcon; nothing new said | "Sign unclear, need a closer look." |

Never pushed: irrelevant signs, the same sign again within a few metres, a full list of exits.
When signs disagree (or a sign and the user's own knowledge), both are said with when each was
seen; the user chooses.

**Earcons**: junction, working, arrived. Kept to this set and introduced before a first walk.
Junction is built (2026-12-04: `"earcon": "junction"` in the speech message, app plays
res/raw/earcon_junction.wav, two soft rising notes, through the TTS queue); working and arrived
not yet.

**Pulled, by voice** (step 1's commands plus new ones; the Read it button stays as a backup,
glasses gestures parked until the firmware update):

| command | example answer |
|---|---|
| "Repeat" / "What was that?" (exists) | the last message, word for word |
| "Read the sign" (exists) | at most 4 items, directional first, room numbers first among text |
| "Where am I?" | "Near room 212. 214 should be ahead." |
| "What's here?" | "Left: 214, from a sign. Straight: 300s. Right: nothing known." (at most 4, goal first) |
| "Which way did the sign say?" | "214, left at the next junction. Sign seen 20 seconds ago." |
| "New goal: ..." | goal intake as at start-up, relevance reset |
| "More detail" / "Less detail" | switches mode, says which |

Later (not in the demo, user 2026-12-03): **"Take me back"** (retrace the graph's turns in
reverse to the last confident node). Cheap once the graph works; first after the demo.

## Evaluation

Replay of the recorded walk (and `walk.mp4` with estimated yaw during development):
- **Ground truth from the user**: the route as a list of junctions and turns, and for each
  junction the correct way to the goal (hand-labelled once, with a small labelling tool).
- Per junction: **correct information**, **wrong statement** (costly, reported separately),
  **silent** (cheap). Plus graph checks: junctions found / missed / extra, turn headings
  right, places attached to the right edge.
- Live: the walk with the glasses, the goal set by voice, logged.

Related work (to cite after checking each against the paper): Kuipers' SSH; the Abstract Map
(Talbot, Schulz et al.: a model of unseen space from signs); SignLoc and SignScene (NUS;
details still to be verified, including the map-rotation ablation); Coughlan/Fusco (sign
reading with a prior map). Position: no prior map, no instrumented building, no robot,
lightweight models in real time.

## Work items (suggested order)

0. **Recording**: phone sends vertical acceleration with yaw; PC record mode saves frames +
   yaw + acceleration; the user re-walks the route. Meanwhile, visual yaw for `walk.mp4`.
1. **Graph model** (`memory.py`): nodes, edges, labels, rooms; unit tests.
2. **Heading snapping + junctions** from turns and `intersection.py` events on a replay;
   check against the hand-labelled route.
3. **Signs into the graph**: arrows in the sign frame -> map frame -> edge votes; room plates
   onto edges with side and trend.
4. **Step detection** from the recorded acceleration; edge lengths.
5. **What gets said** at junctions, the new voice commands, Brief/Detailed, earcons (phone);
   replay scoring.
6. **Live test** on the walk.
