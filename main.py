"""
Virtual Drag & Drop (webcam + hand gesture)

Gesture: pinch INDEX + MIDDLE fingertips together. When the pinch midpoint is
inside a square, drag it; open the pinch to drop. Up to two hands can each drag
a different square (same square is locked to one hand until released).

Why not cvzone.HandDetector?
MediaPipe 0.10+ on Python 3.13 only ships the new "Tasks" API (`HandLandmarker`).
The old `mediapipe.solutions.hands` API was removed, so cvzone's HandTrackingModule
crashes with: AttributeError: module 'mediapipe' has no attribute 'solutions'.
This file uses the official Tasks API instead — same landmark indices (8=index tip,
12=middle tip), fully supported on current MediaPipe.
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.core import base_options as mp_base_options
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)
from mediapipe.tasks.python.vision.core import image as mp_image

# --- MediaPipe hand landmark indices (unchanged from classic MediaPipe) ---
INDEX_TIP = 8
MIDDLE_TIP = 12

# If fingertip distance (pixels) is below this, we treat it as a "pinch / grab"
PINCH_DISTANCE_PX = 45

# Webcam index (0 = default camera)
CAMERA_INDEX = 0

# Start in borderless fullscreen; press F in the OpenCV window to toggle windowed mode.
START_FULLSCREEN = True

# Draggable squares: edge length in camera pixels, and fill blend (lower = more see-through).
BOX_SIDE_PX = 104

# Two hands: max tracked (MediaPipe option).
NUM_HANDS = 2

# Log pinch distance to terminal at most this often (seconds), per hand.
DIST_PRINT_INTERVAL_S = 0.2

# Target camera / pipeline FPS (camera may fall back to a lower rate).
TARGET_CAMERA_FPS = 60
# addWeighted: fill_weight * pink_overlay + (1 - fill_weight) * camera (try 0.22–0.35).
BOX_FILL_ALPHA = 0.28

# Official float16 hand landmarker model (downloaded once into ./models/)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Per-hand overlay colors (BGR): pinch line, hand bbox, grab highlight ring, joint dots.
HAND_VISUAL: tuple[dict[str, tuple[int, int, int]], ...] = (
    {"pinch": (0, 255, 0), "bbox": (0, 230, 0), "ring": (0, 255, 0), "joint": (255, 0, 255)},
    {"pinch": (0, 255, 255), "bbox": (0, 153, 255), "ring": (0, 220, 255), "joint": (255, 153, 255)},
)


@dataclass
class DraggableBox:
    """A square on the screen: position is the center (cx, cy)."""

    cx: int
    cy: int
    side: int  # width and height in pixels
    color: tuple[int, int, int]  # BGR for OpenCV

    def half(self) -> int:
        return self.side // 2

    def contains(self, x: float, y: float) -> bool:
        """True if point (x, y) lies inside the square (inclusive)."""
        h = self.half()
        return (self.cx - h) <= x <= (self.cx + h) and (self.cy - h) <= y <= (self.cy + h)

    def top_left(self) -> tuple[int, int]:
        h = self.half()
        return self.cx - h, self.cy - h

    def draw_fill_on_overlay(self, overlay: np.ndarray) -> None:
        """Solid fill on a copy of the frame; caller blends it for transparency."""
        x, y = self.top_left()
        cv2.rectangle(overlay, (x, y), (x + self.side, y + self.side), self.color, cv2.FILLED)

    def draw_border(self, frame: np.ndarray) -> None:
        """Opaque outline so the square edges stay readable."""
        x, y = self.top_left()
        cv2.rectangle(frame, (x, y), (x + self.side, y + self.side), (255, 255, 255), 2, cv2.LINE_AA)


def ensure_hand_model(model_path: Path) -> None:
    """
    The Tasks API needs a `.task` model file on disk (not bundled in pip the same
    way as before). We store it under ./models/ next to this script and download
    once if missing.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return

    print(f"Downloading hand landmarker model (one-time)...\n  -> {model_path}")
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "VirtualDragDrop/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            model_path.write_bytes(resp.read())
    except (urllib.error.URLError, OSError) as e:
        raise SystemExit(
            "Could not download the MediaPipe hand model. Check your internet connection "
            f"or place 'hand_landmarker.task' manually at:\n  {model_path}\n\nReason: {e}"
        ) from e


def landmarks_to_pixel_list(
    landmarks: list, frame_width: int, frame_height: int
) -> list[list[float]]:
    """
    Convert normalized landmarks (0..1) to pixel [x, y, z] list like cvzone's lmList.
    z is kept as model depth (small scale); we only use x,y for pinch math.
    """
    lm_list: list[list[float]] = []
    for lm in landmarks:
        px = float(lm.x * frame_width)
        py = float(lm.y * frame_height)
        pz = float(lm.z * frame_width)  # scale similar to cvzone mediapipe convention
        lm_list.append([px, py, pz])
    return lm_list


def draw_hand_skeleton(
    frame: np.ndarray,
    landmarks: list,
    frame_width: int,
    frame_height: int,
    *,
    joint_color: tuple[int, int, int] = (255, 0, 255),
    bbox_color: tuple[int, int, int] = (0, 255, 0),
) -> None:
    """Draw white bone lines + colored joint dots + bbox (per-hand colors for two-hand mode)."""
    pts: list[tuple[int, int]] = []
    for lm in landmarks:
        pts.append((int(lm.x * frame_width), int(lm.y * frame_height)))

    for connection in HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(
            frame,
            pts[connection.start],
            pts[connection.end],
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    for p in pts:
        cv2.circle(frame, p, 4, joint_color, cv2.FILLED, lineType=cv2.LINE_AA)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 12
    x1, y1 = max(min(xs) - pad, 0), max(min(ys) - pad, 0)
    x2, y2 = min(max(xs) + pad, frame_width - 1), min(max(ys) + pad, frame_height - 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2, cv2.LINE_AA)


def finger_distance(lm_list: list[list[float]], idx_a: int, idx_b: int) -> float:
    xa, ya = lm_list[idx_a][0], lm_list[idx_a][1]
    xb, yb = lm_list[idx_b][0], lm_list[idx_b][1]
    return math.hypot(xb - xa, yb - ya)


def pinch_midpoint(lm_list: list[list[float]]) -> tuple[float, float]:
    xa, ya = lm_list[INDEX_TIP][0], lm_list[INDEX_TIP][1]
    xb, yb = lm_list[MIDDLE_TIP][0], lm_list[MIDDLE_TIP][1]
    return (xa + xb) / 2.0, (ya + yb) / 2.0


def pick_box_at(boxes: list[DraggableBox], x: float, y: float) -> int | None:
    """Topmost box containing (x, y): later list entries are drawn on top."""
    for i in range(len(boxes) - 1, -1, -1):
        if boxes[i].contains(x, y):
            return i
    return None


def pick_box_at_excluding(
    boxes: list[DraggableBox], x: float, y: float, exclude_indices: set[int]
) -> int | None:
    """Like pick_box_at but skips box indices already held by the other hand."""
    for i in range(len(boxes) - 1, -1, -1):
        if i in exclude_indices:
            continue
        if boxes[i].contains(x, y):
            return i
    return None


@dataclass
class HandGrabState:
    box_index: int | None = None
    off_x: float = 0.0
    off_y: float = 0.0

    def clear(self) -> None:
        self.box_index = None
        self.off_x = 0.0
        self.off_y = 0.0


def get_primary_screen_size() -> tuple[int, int]:
    """Pixel size of the primary monitor (used if OpenCV has not reported a client rect yet)."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except (AttributeError, OSError):
            pass
    return 1920, 1080


def window_client_size(window_name: str, fallback: tuple[int, int]) -> tuple[int, int]:
    """Width/height of the area OpenCV draws into (fullscreen = full monitor on Windows)."""
    _x, _y, rw, rh = cv2.getWindowImageRect(window_name)
    if rw >= 32 and rh >= 32:
        return rw, rh
    return fallback


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    model_path = script_dir / "models" / "hand_landmarker.task"
    ensure_hand_model(model_path)

    # VIDEO mode: two hands, slightly lower confidence thresholds = snappier tracking.
    options = HandLandmarkerOptions(
        base_options=mp_base_options.BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = HandLandmarker.create_from_options(options)

    # CAP_DSHOW on Windows often yields faster capture / higher FPS than MSMF default.
    if sys.platform == "win32":
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        landmarker.close()
        raise SystemExit(
            f"Could not open camera {CAMERA_INDEX}. "
            "Close other apps using the webcam or try CAMERA_INDEX = 1 in main.py."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, TARGET_CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    pink = (255, 0, 255)
    s = BOX_SIDE_PX
    boxes: list[DraggableBox] = [
        DraggableBox(150, 120, s, pink),
        DraggableBox(320, 180, s, pink),
        DraggableBox(480, 100, s, pink),
        DraggableBox(200, 320, s, pink),
        DraggableBox(450, 340, s, pink),
        DraggableBox(620, 120, s, pink),
        DraggableBox(800, 180, s, pink),
        DraggableBox(980, 100, s, pink),
        DraggableBox(740, 320, s, pink),
        DraggableBox(930, 340, s, pink),
    ]

    hand_states: list[HandGrabState] = [HandGrabState() for _ in range(NUM_HANDS)]
    last_dist_print = [0.0] * NUM_HANDS

    window = "Virtual Drag & Drop"
    screen_w, screen_h = get_primary_screen_size()
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    use_fullscreen = START_FULLSCREEN
    cv2.setWindowProperty(
        window,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if use_fullscreen else cv2.WINDOW_NORMAL,
    )
    if not use_fullscreen:
        cv2.resizeWindow(window, min(1280, screen_w - 80), min(720, screen_h - 80))

    # VIDEO mode requires strictly increasing timestamps (~60 FPS tick for faster tracking).
    timestamp_ms = 0
    prev_tick = time.perf_counter()
    fps_smoothed = 30.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame grab failed — exiting.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            timestamp_ms += 16  # ~60 FPS; monotonic increase is what MediaPipe needs
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_frame = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect_for_video(mp_frame, timestamp_ms)

            hands_list = result.hand_landmarks or []
            n_det = min(len(hands_list), NUM_HANDS)

            for hi in range(NUM_HANDS):
                if hi >= n_det:
                    hand_states[hi].clear()

            pinch_active = [False] * NUM_HANDS
            mid_pts: list[tuple[float, float]] = [(0.0, 0.0)] * NUM_HANDS

            for hi, hand_lms in enumerate(hands_list[:NUM_HANDS]):
                vis = HAND_VISUAL[hi]
                lm_list = landmarks_to_pixel_list(hand_lms, w, h)
                draw_hand_skeleton(
                    frame,
                    hand_lms,
                    w,
                    h,
                    joint_color=vis["joint"],
                    bbox_color=vis["bbox"],
                )

                dist = finger_distance(lm_list, INDEX_TIP, MIDDLE_TIP)
                pa = dist < PINCH_DISTANCE_PX
                pinch_active[hi] = pa
                mx, my = pinch_midpoint(lm_list)
                mid_pts[hi] = (mx, my)

                if pa:
                    box_here = pick_box_at(boxes, mx, my)
                    if box_here is not None:
                        now = time.perf_counter()
                        if now - last_dist_print[hi] >= DIST_PRINT_INTERVAL_S:
                            lr = "?"
                       qq     if result.handedness and hi < len(result.handedness) and result.handedness[hi]:
                                c0 = result.handedness[hi][0]
                                lr = c0.category_name or c0.display_name or "?"
                            print(
                                f"[Hand {hi + 1} {lr}] pinch distance: {dist:.1f} px "
                                f"(inside box #{box_here})",
                                flush=True,
                            )
                            last_dist_print[hi] = now

                    p1 = (int(lm_list[INDEX_TIP][0]), int(lm_list[INDEX_TIP][1]))
                    p2 = (int(lm_list[MIDDLE_TIP][0]), int(lm_list[MIDDLE_TIP][1]))
                    cv2.line(frame, p1, p2, vis["pinch"], 2, cv2.LINE_AA)
                    cv2.circle(frame, (int(mx), int(my)), 6, vis["pinch"], cv2.FILLED, cv2.LINE_AA)

                wx, wy = int(lm_list[0][0]), int(lm_list[0][1])
                tag = f"H{hi + 1}"
                if result.handedness and hi < len(result.handedness) and result.handedness[hi]:
                    c0 = result.handedness[hi][0]
                    tag = (c0.category_name or c0.display_name or "?")[:4]
                cv2.putText(
                    frame,
                    tag,
                    (max(wx - 20, 5), max(wy - 18, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    vis["pinch"],
                    2,
                    cv2.LINE_AA,
                )

            for hi in range(n_det):
                if not pinch_active[hi]:
                    hand_states[hi].clear()
                    continue
                mx, my = mid_pts[hi]
                taken = {
                    hand_states[j].box_index
                    for j in range(NUM_HANDS)
                    if j != hi and hand_states[j].box_index is not None
                }
                st = hand_states[hi]
                if st.box_index is None:
                    idx = pick_box_at_excluding(boxes, mx, my, taken)
                    if idx is not None:
                        st.box_index = idx
                        st.off_x = boxes[idx].cx - mx
                        st.off_y = boxes[idx].cy - my
                else:
                    boxes[st.box_index].cx = int(mx + st.off_x)
                    boxes[st.box_index].cy = int(my + st.off_y)

            # Semi-transparent fills: blend a pink overlay onto the camera, then draw sharp borders.
            overlay = frame.copy()
            for box in boxes:
                box.draw_fill_on_overlay(overlay)
            cv2.addWeighted(overlay, BOX_FILL_ALPHA, frame, 1.0 - BOX_FILL_ALPHA, 0, frame)
            for box in boxes:
                box.draw_border(frame)
            for hi in range(NUM_HANDS):
                st = hand_states[hi]
                if st.box_index is None or not pinch_active[hi]:
                    continue
                box = boxes[st.box_index]
                hx = box.half()
                vis = HAND_VISUAL[hi]
                cv2.rectangle(
                    frame,
                    (box.cx - hx - 4, box.cy - hx - 4),
                    (box.cx + hx + 4, box.cy + hx + 4),
                    vis["ring"],
                    2,
                    cv2.LINE_AA,
                )

            now_tick = time.perf_counter()
            dt_fps = now_tick - prev_tick
            prev_tick = now_tick
            if 1e-6 < dt_fps < 0.5:
                fps_smoothed = 0.9 * fps_smoothed + 0.1 * (1.0 / dt_fps)

            fps_text = f"FPS: {fps_smoothed:.0f}"
            (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(
                frame,
                fps_text,
                (w - tw - 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                "Two hands: pinch INDEX+MIDDLE in a square to drag | open pinch to drop",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press Q to quit   |   F = toggle fullscreen / window",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Hand + boxes are computed in camera pixel space, then scaled up so the
            # image fills the window (no gray letterboxing when the window is large).
            dw, dh = window_client_size(window, (screen_w, screen_h))
            display = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("f"), ord("F")):
                use_fullscreen = not use_fullscreen
                cv2.setWindowProperty(
                    window,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if use_fullscreen else cv2.WINDOW_NORMAL,
                )
                if not use_fullscreen:
                    cv2.resizeWindow(window, min(1280, screen_w - 80), min(720, screen_h - 80))
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
