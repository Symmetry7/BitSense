# Real-time conveyor belt counter — Guardex AI, Task 1

A fixed, off-angle CCTV-style camera watches a moving belt. The system reports three live numbers:

1. **Count**: how many objects have crossed the count line
2. **Object speed**: the speed of each object, in cm/s
3. **Belt speed**: the speed of the belt itself in cm/s, plus a RUNNING / STOPPED status

It uses no deep-learning model, only classic OpenCV and NumPy. It processes about **90 FPS on a laptop CPU** and about **70 FPS on a single CPU thread** at 960×540, so it fits small edge hardware.

**Demo video:** [`output/demo.mp4`](output/demo.mp4) (all 6 tests, captioned, 2× speed)

## Test set-up (home-made conveyor)

- **Belt:** a plain yellow cloth on a table, pulled by winding one end onto a rolling pin.
- **Speed scale:** red tape marks every **10 cm** along the far edge of the belt.
- **Camera:** a phone at 720p / 30 fps on a stand, off-angle, looking down at the belt like a CCTV camera.
- **Objects:** a black earbud case, two green tape rolls, a white/blue bottle and a white box.

## How it works

```
frame ─► belt colour mask ─► holes in the belt = objects ─► split touching blobs
                                                               │
tape marks ─► belt speed (cm/s) ──────┐                        ▼
                                      ├──► tracker (predicts with belt motion) ─► count line
perspective calibration (cm scale) ───┘                        │
                                                               ▼
                                                   per-object speed (cm/s)
```

1. **Belt = colour, objects = "holes" in the belt.** The belt colour is learned automatically from the first frame (HSV hue + saturation). An object is any non-belt region fully surrounded by belt. Hue barely changes when the light changes, and the brightness limit is relative to the belt's own current brightness. That is why a light change does not break detection.
2. **Perspective calibration (automatic).** The red marks give a cm scale along the far edge. The woven stripe across the cloth is a straight line perpendicular to the belt. Seen at two moments, the stripe gives the vanishing point of "across the belt". Any image point can then be projected to the far edge along that direction, which gives its along-belt position in **cm**. So objects near and far from the camera are measured in the same units, even though the camera is tilted.
3. **Belt speed** comes from tracking the tape marks frame to frame (median displacement → cm/s). It works when the belt is empty, and it is independent of the objects. If the speed stays near 0, the status is **STOPPED**.
4. **Tracking.** Each track is predicted forward by the belt's own motion, so when the belt stops, the predictions stop too. Detections are matched by distance along the belt and by box overlap.
5. **Counting.** An object is counted once, when its smoothed position crosses the count line in the belt's direction. A stopped or wobbling object is never counted twice.
6. **Object speed** is a line fit of the object's along-belt position over the last ~0.6 s. It uses the object's **bottom point** (where it touches the belt), because the centre of a tall object is above the belt and looks faster to an angled camera (parallax).
7. **Touching objects.** If a blob is not convex (two objects leave a "waist"), it is split with a distance transform and watershed.
8. **Light failure.** If the frame is too dark to see, the system shows **LOW LIGHT** and holds its state instead of guessing.
9. **SLIP? flag.** An object moving clearly slower or faster than the belt for a while is flagged. On a real line this means a jam or a stuck object.

## Results on the 7 test clips

| Clip | What it tests | Objects | Counted | Notes |
|---|---|---|---|---|
| 0 | empty belt | 0 | 0 | belt speed measured with no objects on it |
| 1 | normal flow | 5 | **5** | |
| 2 | touching objects | 5 | 4 | rolls side by side split correctly; bottle standing directly in front of the earbud case counted as 1 |
| 3 | uneven spacing | 5 | 3 | the pair and the long gap are fine; a 3-object cluster (2 rolls + bottle in front) counted as 1 |
| 4 | belt stops twice | 5 | **5** | STOPPED at 13–18 s and 41–45 s; no double counts |
| 5 | light off / on | 5 | **5** | LOW LIGHT hold while dark, no false counts |
| 6 | mixed | 5 | 4 | two rolls stacked one behind the other counted as 1 |

**Total: 26 / 30 objects (87%), 0 false counts.** All 4 misses come from **occlusion**: one object standing in front of another from the camera's view, so they look like one shape.

**Belt speed check (clip 1):** the tape-based belt speed was compared with a second, independent measurement, the movement of the cloth's stripe. The results were 2.14 vs 2.13 cm/s and 2.04 vs 1.84 cm/s over two 8–10 s windows.

## Where it fails: objects hiding behind each other

This is the main weakness. You can see it in the demo, so here is the full story.

**What happens.** When two objects are close together *across* the belt, one ends up in front of the other from the camera's point of view. Examples: the bottle standing in front of the earbud case in clip 2, the 2 rolls + bottle cluster in clip 3, the two stacked rolls in clip 6. To the camera they become one single shape, and the system counts them as **one object**. All 4 misses in the results table are this case.

**What works.** Objects that touch *side by side* still leave a small "waist" between them (like the two rolls in clip 2). The system finds that waist and splits them correctly, so "touching" by itself is handled. The problem is only "one object hidden behind another".

**Why it happens.** The camera is mounted low and at an angle (about 45°), like many existing CCTV cameras. From that angle, a taller object in front can cover part of the object behind it. From the pixels alone there is really no clean edge left to cut on.

**What I tried, and why I did not keep it.**
- *Splitting by colour* (a black case + a white bottle = 2 colours): it also split single objects that have two colours, such as the bottle's blue cap and white body.
- *Estimating "this blob is 2× bigger than normal, so it must be 2 objects"*: on an angled camera the same object measured anywhere from ~100 to ~300 cm², so size could not tell one from two.
- *Re-counting an object whose track restarts right after the line*: this created double counts.

Every one of these turned some misses into **false extra counts**. On a factory line, I think over-counting is worse than under-counting, because it creates stock that does not exist. So I kept the system strict: currently **0 false counts**, with occlusion reported as a known miss.

**How I would fix it on a real line** (cheapest first):
1. **Mount the camera more top-down** (60–90°). Objects can't hide behind each other when you look from above. This is the standard way to place a camera over a conveyor, and it costs nothing in code.
2. **Guide rails** so products move in single file. Most real lines already do this, and then objects can only touch end-to-end, which the system splits.
3. **A small detector** (e.g. YOLO-nano) trained on a few hundred frames of the real product. It can learn what a partly hidden object looks like. It would replace only the detection step; the calibration, belt speed, tracking and counting stay the same.

## Other limitations

- **The colour approach assumes the belt colour differs from the products.** On a real belt, learn the belt appearance (or use background modelling of the moving belt) instead.
- **Calibration** uses the cloth stripe for the perspective. In a factory this would be a one-time install step: a printed board, or 4 clicked points.
- **The test camera moved between some recordings** (clips 1, 2, 3 and 4–6 are different positions). The system recalibrates itself at the start of each video. A real CCTV camera stays fixed, so this would run once.

## Run it

```bash
pip install -r requirements.txt

# one video -> annotated video + CSV of count events
python conveyor_counter.py --video videos/clip1.mp4 --out output/clip1_out.mp4 --csv output/clip1.csv

# live window (press Esc to quit); works with a webcam index or an RTSP url too
python conveyor_counter.py --video videos/clip4.mp4 --show

# all test clips, then the combined demo video
./run_all.sh
python make_demo.py
```

Useful options:
- `--line 0.3`: position of the count line (0 = left edge of the frame, 1 = right)
- `--start 8`: skip the first N seconds
- `--min-cm2 8`: smallest object, in real cm²

## Files

- `conveyor_counter.py`: the whole system (detection, calibration, tracking, counting, speeds, overlay)
- `run_all.sh`: runs every test clip and prints the counts
- `make_demo.py`: builds the captioned demo video
- `videos/`: the 7 raw test clips
- `output/`: annotated videos, per-clip CSV logs, `demo.mp4`
- `PLAN.md`: plan of action
