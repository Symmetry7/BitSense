"""Joins the annotated outputs into one demo video with a caption per test.
Shown at 2x speed (the hand-pulled belt is slow); every frame was processed live."""
import cv2

PARTS = [
    ("clip1", "Test 1 - normal flow, even spacing"),
    ("clip2", "Test 2 - touching objects (rolls side by side)"),
    ("clip3", "Test 3 - uneven spacing: pair, long gap, cluster"),
    ("clip4", "Test 4 - belt stops twice and restarts"),
    ("clip5", "Test 5 - light switched off and on"),
    ("clip6", "Test 6 - everything mixed"),
]
SPEEDUP = 2

out = None
for name, caption in PARTS:
    cap = cv2.VideoCapture(f"output/{name}_out.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % SPEEDUP:
            continue
        h, w = f.shape[:2]
        if out is None:
            out = cv2.VideoWriter("output/demo_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cv2.rectangle(f, (0, h - 34), (w, h), (30, 30, 30), -1)
        cv2.putText(f, f"{caption}   [{SPEEDUP}x speed]", (10, h - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        out.write(f)
    cap.release()
out.release()
print("written output/demo_raw.mp4")
