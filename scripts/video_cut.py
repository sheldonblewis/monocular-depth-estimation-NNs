"""Cut the two source videos for the San Francisco page.

    cd scripts && python video_cut.py ../runs/gate/source.mp4 ../runs/street/source.webm ../runs

Writes runs/street/clip.mp4, 0:06 to 0:37 of the street video at 1280x720, which the path and depth scripts read.
Writes runs/joined.mp4, the frames the page shows from both videos at 1920x1080. The bridge frames in it were filmed at
25 a second and the street frames at 30, so scripts/video_join.swift then gives each frame its own time.
"""
import sys
from pathlib import Path

import cv2

from flight_pack import GATE, STREET

FROM = 180                                                       # the street clip starts at this frame of its source

if __name__ == "__main__":
    gate, street, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    (out / "street").mkdir(parents=True, exist_ok=True)
    code = cv2.VideoWriter_fourcc(*"avc1")
    joined, clip = cv2.VideoWriter(str(out / "joined.mp4"), code, 30, (1920, 1080)), cv2.VideoWriter(str(out / "street/clip.mp4"), code, 30, (1280, 720))
    video = cv2.VideoCapture(gate)
    for n in range(GATE[1]):
        video.grab()
        if n >= GATE[0]:
            joined.write(cv2.resize(video.retrieve()[1], (1920, 1080), interpolation=cv2.INTER_AREA))
    video = cv2.VideoCapture(street)
    for n in range(FROM + 933):
        video.grab()
        if n >= FROM:
            frame = video.retrieve()[1]
            clip.write(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA))
            if STREET[0] <= n - FROM < STREET[1]:
                joined.write(frame)
    joined.release(), clip.release()
