# PiCamera2 Flask Dashboard: Remote USB Camera Streaming & ORB Object Tracking

This project hosts a lightweight Flask dashboard that captures frames from a Raspberry Pi camera (or USB webcam exposed through PiCamera2) and serves them as an MJPEG stream. The landing page shows the live feed, current CPU/GPU temperatures, lets you capture still images on demand, and now supports ORB-based object tracking with a user-defined region of interest (ROI).

## Requirements

- Raspberry Pi running Raspberry Pi OS (Bullseye or newer)
- Camera Module supported by PiCamera2
- Python 3.9+ with the following packages:
	- `flask`
	- `picamera2`
	- `opencv-python`
	- `numpy` (pulled in automatically with OpenCV, listed here for clarity)

Install the PiCamera2 stack from Raspberry Pi OS repositories:

```bash
sudo apt update
sudo apt install python3-picamera2
```

Then install Flask and OpenCV (a virtual environment is recommended):

```bash
python3 -m pip install flask opencv-python
```

## Running the server

Start the dashboard directly:

```bash
python3 main.py
```

The app binds to `0.0.0.0:5000`, so you can open the dashboard from the Pi itself or another device on the same network at:

- Dashboard: `http://<pi-address>:5000/`
- Direct MJPEG feed (for tooling like `ffplay`): `http://<pi-address>:5000/video_feed`

## How it works

- `main.py` initializes `Picamera2` with a 640×480 RGB preview configuration.
- Frames are captured in a loop, converted from RGB/RGBA into OpenCV's BGR format, optionally annotated with ORB tracking overlays, and encoded to JPEG.
- The `/` route renders `templates/index.html`, which embeds the MJPEG stream, polls `/api/metrics` for CPU/GPU temperatures, and exposes snapshot plus tracking controls.
- Captured frames are written to the `captures/` directory and can be downloaded from the browser via the provided link.
- ORB templates are created from the ROI you draw; matches are visualised directly on the stream so you can confirm the tracker lock.

## Using ORB tracking

1. Open the dashboard in your browser at `http://<pi-address>:5000/`.
2. Move your mouse (or finger on touch devices) over the live feed and drag a rectangle around the object you want to follow.
3. The server extracts ORB features from that ROI. Once enough matches are found, the tracker locks and a green outline appears around the detected object. Orange outlines indicate the tracker is still searching.
4. Use the **Clear Tracking** button to stop tracking and pick a new object at any time.

The metrics panel shows current match counts and whether the tracker is scanning or locked. If the ROI lacks distinctive features, try a larger region or one with more texture.

## Customization tips

- **Resolution**: tweak the `size` tuple in `camera.create_preview_configuration` to change the frame dimensions.
- **Port/host**: adjust the `app.run` call at the bottom of `main.py` if you need a different binding.
- **Capture naming**: update the filename pattern in the `/capture` route if you prefer a different naming scheme.
- **Tracking sensitivity**: the ORB detector keeps the top 1,000 features. Tune the matcher distance threshold or minimum match counts in `annotate_tracking` if you need tighter or looser locks.
- **Color handling**: frames are normalized from RGB/RGBA to BGR before encoding, fixing the typical red/blue swap issue when viewing the feed in OpenCV-based tooling.

## Troubleshooting

- If the stream does not appear, confirm the camera is enabled via `libcamera-hello` and that no other program is using it.
- Safari and some security cameras prefer HTTPS; for local testing, Chrome or Firefox is the most reliable MJPEG viewer.
- If GPU temperature reads `--`, ensure `vcgencmd` is installed (`sudo apt install libraspberrypi-bin`).
- For tracking, ensure the selected ROI has enough edges/corners; uniform regions (like solid colors) yield too few ORB matches.
- To stop the server, press `Ctrl+C` in the terminal running `main.py`.
