"""
Adaptive Brightness Controller
--------------------------------
Uses hand-tracking (thumb-index finger distance) to control screen
brightness in real time, with a color-coded on-screen feedback bar.

macOS version — sets brightness via the private CoreDisplay framework
(the same undocumented method apps like Lunar/MonitorControl use),
called directly through ctypes. Works on Intel and Apple Silicon Macs,
built-in display. No extra CLI tools or brew installs needed.

Run:
    python brightness_controller.py

Press 'q' to quit.
"""

import subprocess
import time
import cv2
import mediapipe as mp
import math
import numpy as np

# ---------------------------------------------------------------
# 1. SETUP
# ---------------------------------------------------------------

# MediaPipe hand-tracking setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Webcam setup
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

# Distance calibration — tune these two numbers based on your camera/hand size.
# MIN_DIST = fingers pinched together (closed) -> brightness 0
# MAX_DIST = fingers fully spread -> brightness 100
MIN_DIST = 20
MAX_DIST = 200

# Landmark indices for thumb tip and index-finger tip (MediaPipe hand model)
THUMB_TIP = 4
INDEX_TIP = 8

# ---------------------------------------------------------------
# 1b. macOS BRIGHTNESS CONTROL (AppleScript key-simulation)
# ---------------------------------------------------------------
# CoreDisplay's private symbols aren't reachable via dlopen on modern
# macOS (SIP hides private-framework files from raw path access), so
# instead we simulate the physical brightness-up/down keys via
# System Events. This is OS-level and needs no private API at all.
#
# Each key press moves the display ~1/16th (6.25%) of full range.
# Since macOS gives no public way to *read* current brightness either,
# we track an internal estimate and issue only as many key presses as
# needed to close the gap to the target.

BRIGHTNESS_STEP_PCT = 100 / 16  # ~6.25% per key press
KEY_CODE_UP = 144
KEY_CODE_DOWN = 145

# Throttle: don't spam osascript every frame — only act every N seconds
# and only if the target has actually moved by at least one step.
_last_apply_time = 0.0
APPLY_COOLDOWN = 0.4  # seconds


def _press_brightness_key(direction, times):
    if times <= 0:
        return
    key_code = KEY_CODE_UP if direction == "up" else KEY_CODE_DOWN
    script = (
        f'tell application "System Events"\n'
        f"repeat {times} times\n"
        f"key code {key_code}\n"
        f"end repeat\n"
        f"end tell"
    )
    subprocess.run(["osascript", "-e", script], check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def set_mac_brightness(target_pct, current_estimate_pct):
    """Move actual brightness toward target_pct by simulating key presses.
    Returns the new brightness estimate (snapped to the nearest step)."""
    global _last_apply_time

    now = time.time()
    delta = target_pct - current_estimate_pct
    steps = round(delta / BRIGHTNESS_STEP_PCT)

    if steps == 0 or (now - _last_apply_time) < APPLY_COOLDOWN:
        return current_estimate_pct

    direction = "up" if steps > 0 else "down"
    _press_brightness_key(direction, abs(steps))
    _last_apply_time = now

    new_estimate = current_estimate_pct + steps * BRIGHTNESS_STEP_PCT
    return max(0.0, min(100.0, new_estimate))


# ---------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------

def get_distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def map_range(value, in_min, in_max, out_min, out_max):
    """Map value from one range to another, clamped to out range."""
    value = max(min(value, in_max), in_min)
    return int(np.interp(value, [in_min, in_max], [out_min, out_max]))


def draw_brightness_bar(img, brightness_pct):
    """Draw a vertical bar on screen that fills and changes color
    (green = bright, red = dim) based on current brightness."""
    bar_x, bar_y_top, bar_y_bottom = 50, 150, 400
    bar_height = bar_y_bottom - bar_y_top
    filled_height = int((brightness_pct / 100) * bar_height)
    fill_y_top = bar_y_bottom - filled_height

    # Color interpolates from red (low) to green (high)
    green = int((brightness_pct / 100) * 255)
    red = int(255 - green)
    color = (0, green, red)  # BGR format

    # Outline
    cv2.rectangle(img, (bar_x, bar_y_top), (bar_x + 35, bar_y_bottom), (255, 255, 255), 2)
    # Fill
    cv2.rectangle(img, (bar_x, fill_y_top), (bar_x + 35, bar_y_bottom), color, cv2.FILLED)
    # Percentage text
    cv2.putText(img, f'{brightness_pct}%', (bar_x - 10, bar_y_top - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


# ---------------------------------------------------------------
# 3. MAIN LOOP
# ---------------------------------------------------------------

def main():
    current_brightness = 50   # what the bar displays (last target)
    brightness_estimate = 50  # our best guess of actual screen brightness

    while True:
        success, img = cap.read()
        if not success:
            print("Could not read from webcam. Exiting.")
            break

        img = cv2.flip(img, 1)  # mirror view, feels more natural
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_img)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                h, w, _ = img.shape
                landmarks = hand_landmarks.landmark

                # Get pixel coordinates of thumb tip and index tip
                thumb = (int(landmarks[THUMB_TIP].x * w), int(landmarks[THUMB_TIP].y * h))
                index = (int(landmarks[INDEX_TIP].x * w), int(landmarks[INDEX_TIP].y * h))

                # Draw line + circles between the two points
                cv2.circle(img, thumb, 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, index, 10, (255, 0, 255), cv2.FILLED)
                cv2.line(img, thumb, index, (255, 0, 255), 3)

                # Distance -> brightness mapping (this is our target)
                distance = get_distance(thumb, index)
                target_brightness = map_range(distance, MIN_DIST, MAX_DIST, 0, 100)

                # Nudge actual screen brightness toward target via key simulation
                try:
                    brightness_estimate = set_mac_brightness(target_brightness, brightness_estimate)
                except Exception as e:
                    cv2.putText(img, f"Brightness control error: {e}", (10, 470),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                # Bar shows where your fingers are asking it to go
                current_brightness = target_brightness

        # Always draw the feedback bar (shows last known brightness even if hand not detected)
        draw_brightness_bar(img, current_brightness)

        cv2.putText(img, "Press 'q' to quit", (400, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Adaptive Brightness Controller", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
