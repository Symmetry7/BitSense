# Plan of action — conveyor belt counter

> DRAFT: Vinayak, rewrite this in your own words before submitting.

## Goal
From one fixed, off-angle camera, give the plant manager three live numbers:
- the object count
- the speed of each object
- the speed of the belt

It must run in real time on an edge device, so no large models.

## Steps

1. **Build a realistic test line.** A plain cloth belt is pulled by a rolling pin, with red tape every 10 cm along the edge as a speed scale. A phone acts as the CCTV camera: fixed, off-angle, 720p.
2. **Record the hard cases separately:**
   - empty belt
   - normal flow
   - touching objects
   - uneven gaps
   - belt stopping
   - light switched off
   - a mixed run
3. **Detect objects without a model.** Learn the belt colour, then treat anything surrounded by belt as an object. Use hue (colour) because it stays stable when the light changes.
4. **Calibrate for perspective.** Use the tape marks for the cm scale, and a straight line across the belt for the camera tilt. Everything is then measured in cm, not pixels.
5. **Measure belt speed from the belt itself** (the tape marks), not from the objects. It then also works when the belt is empty, and it tells us when the belt has stopped.
6. **Track and count.** Predict each object's next position using the belt speed. Count an object once when it crosses a line, in the belt direction only.
7. **Handle the line's real problems:**
   - split touching objects
   - never double-count stopped objects
   - pause on darkness
   - flag objects that move differently from the belt (slip or jam)
8. **Test on every clip, fix, and repeat.** Check each count against what really happened, not just the total. Keep a fix only if it does not break another clip.
9. **Report honestly:** 26/30 objects with 0 false counts. The remaining misses are occlusion, and the README lists the next steps to fix them.
