# Adaptive Brightness Controller

A vision-based tool that controls your system's screen brightness using
hand gestures — spread your thumb and index finger apart to brighten the
screen, bring them together to dim it. A live on-screen bar gives visual
feedback, transitioning from red (dim) to green (bright).

## How it works

1. **Hand tracking** — [MediaPipe](https://google.github.io/mediapipe/) detects
   21 hand landmarks in real time from the webcam feed.
2. **Distance calculation** — the Euclidean distance between the thumb tip
   and index-finger tip is measured each frame.
3. **Mapping** — that distance is linearly mapped to a 0–100 brightness range.
4. **Hardware control** — on macOS, brightness is set by calling the private
   `CoreDisplay` framework directly via `ctypes` (the same undocumented method
   apps like Lunar and MonitorControl use). This works on both Intel and
   Apple Silicon Macs for the built-in display, with no extra CLI tools or
   `brew` installs required.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
pip install -r requirements.txt
python brightness_controller.py
```

Press `q` to quit.

## Calibration

If the brightness doesn't respond well to your hand size / camera distance,
tune these two constants at the top of `brightness_controller.py`:

```python
MIN_DIST = 20   # pixel distance when fingers are pinched together
MAX_DIST = 200  # pixel distance when fingers are fully spread
```

Print `distance` inside the loop for a frame or two to find good values for
your setup.

## Notes

- macOS may prompt for Screen Recording / Accessibility permissions for your
  terminal the first time you run this (since it does webcam capture +
  system-level display control). Allow it, then restart the terminal if the
  prompt reappears.
- Works best in good, even lighting for reliable hand detection.

## Tech stack

Python · OpenCV · MediaPipe · ctypes (CoreDisplay)
