from datetime import datetime
from pathlib import Path
import re
import subprocess
import threading

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
from picamera2 import Picamera2


APP_ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = APP_ROOT / "captures"
CAPTURE_DIR.mkdir(exist_ok=True)

app = Flask(__name__)


camera = Picamera2()
camera.configure(camera.create_preview_configuration(main={"format": "XRGB8888", "size": (640, 480)}))
camera.start()

camera_lock = threading.Lock()
frame_lock = threading.Lock()
latest_frame = None

tracking_lock = threading.Lock()
orb_detector = cv2.ORB_create(1000, 1.2)
bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

tracking_state = {
    "active": False,
    "template_kp": None,
    "template_des": None,
    "template_shape": None,
    "roi": None,
    "matches": 0,
    "found": False,
}


def _capture_frame():
    """Grab a frame from the camera and normalize color channels to BGR."""
    global latest_frame
    with camera_lock:
        frame = camera.capture_array()

    if frame.ndim == 3:
        # Picamera2 delivers RGB/RGBA data; OpenCV expects BGR when encoding.
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    with frame_lock:
        latest_frame = frame.copy()

    return frame


def _clamp_roi(x: int, y: int, w: int, h: int, frame_shape):
    height, width = frame_shape[:2]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def reset_tracking():
    with tracking_lock:
        tracking_state.update({
            "active": False,
            "template_kp": None,
            "template_des": None,
            "template_shape": None,
            "roi": None,
            "matches": 0,
            "found": False,
        })


def set_tracking_template(base_frame, roi):
    x, y, w, h = roi
    if w < 20 or h < 20:
        raise ValueError("ROI too small. Select a larger area.")

    roi_frame = base_frame[y:y + h, x:x + w]
    if roi_frame.size == 0:
        raise ValueError("ROI is empty. Please try again.")

    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    template_kp, template_des = orb_detector.detectAndCompute(gray, None)

    if template_des is None or len(template_kp) < 4:
        raise ValueError("Not enough features in selected ROI for tracking.")

    with tracking_lock:
        tracking_state.update({
            "active": True,
            "template_kp": template_kp,
            "template_des": template_des,
            "template_shape": gray.shape,
            "roi": (x, y, w, h),
            "matches": 0,
            "found": False,
        })


def annotate_tracking(frame):
    with tracking_lock:
        if not tracking_state["active"]:
            return frame
        template_kp = tracking_state["template_kp"]
        template_des = tracking_state["template_des"]
        template_shape = tracking_state["template_shape"]
        roi = tracking_state["roi"]

    if template_des is None or template_kp is None:
        return frame

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_kp, frame_des = orb_detector.detectAndCompute(frame_gray, None)

    matches_count = 0
    found = False
    overlay_polygon = None

    if frame_des is not None and len(frame_des) > 0:
        matches = bf_matcher.match(template_des, frame_des)
        if matches:
            matches = sorted(matches, key=lambda m: m.distance)
            good_matches = [m for m in matches if m.distance < 70][:80]
            matches_count = len(good_matches)

            if matches_count >= 6:
                src_pts = np.float32([template_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([frame_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

                try:
                    homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                except cv2.error:
                    homography = None
                    mask = None

                if homography is not None:
                    h_temp, w_temp = template_shape
                    corners = np.float32([[0, 0], [w_temp, 0], [w_temp, h_temp], [0, h_temp]]).reshape(-1, 1, 2)
                    projected = cv2.perspectiveTransform(corners, homography)
                    overlay_polygon = projected
                    found = mask is not None and mask.sum() >= 4

                if not found and matches_count >= 10:
                    rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(dst_pts)
                    overlay_polygon = np.array([
                        [[rect_x, rect_y]],
                        [[rect_x + rect_w, rect_y]],
                        [[rect_x + rect_w, rect_y + rect_h]],
                        [[rect_x, rect_y + rect_h]],
                    ], dtype=np.float32)
                    found = True

    if overlay_polygon is None and roi is not None:
        x, y, w, h = roi
        overlay_polygon = np.array([
            [[x, y]],
            [[x + w, y]],
            [[x + w, y + h]],
            [[x, y + h]],
        ], dtype=np.float32)

    if overlay_polygon is not None:
        height, width = frame.shape[:2]
        overlay_polygon[:, 0, 0] = np.clip(overlay_polygon[:, 0, 0], 0, width - 1)
        overlay_polygon[:, 0, 1] = np.clip(overlay_polygon[:, 0, 1], 0, height - 1)
        color = (0, 255, 0) if found else (0, 165, 255)
        cv2.polylines(frame, [np.int32(overlay_polygon)], True, color, 2)

    cv2.putText(frame, f"ORB matches: {matches_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    with tracking_lock:
        tracking_state["matches"] = int(matches_count)
        tracking_state["found"] = bool(found)

    return frame


def generate_frames():
    while True:
        frame = _capture_frame()
        frame = annotate_tracking(frame)
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


def get_cpu_temp():
    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        milli_c = int(temp_path.read_text().strip())
        return round(milli_c / 1000, 1)
    except (FileNotFoundError, ValueError):
        return None


def get_gpu_temp():
    try:
        output = subprocess.check_output(["vcgencmd", "measure_temp"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    match = re.search(r"temp=([0-9.]+)", output)
    if match:
        return round(float(match.group(1)), 1)
    return None


@app.route("/")
def index():
    cpu_temp = get_cpu_temp()
    gpu_temp = get_gpu_temp()
    return render_template("index.html", cpu_temp=cpu_temp, gpu_temp=gpu_temp)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/metrics")
def api_metrics():
    with tracking_lock:
        tracking_info = {
            "active": bool(tracking_state["active"]),
            "matches": int(tracking_state["matches"]),
            "found": bool(tracking_state["found"]),
        }
    return jsonify({
        "cpu_temp": get_cpu_temp(),
        "gpu_temp": get_gpu_temp(),
        "tracking": tracking_info,
    })


@app.route("/tracking/set", methods=["POST"])
def tracking_set():
    payload = request.get_json(silent=True) or {}

    try:
        x = int(payload.get("x", 0))
        y = int(payload.get("y", 0))
        width = int(payload.get("width", 0))
        height = int(payload.get("height", 0))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "Invalid ROI payload."}), 400

    with frame_lock:
        frame = None if latest_frame is None else latest_frame.copy()

    if frame is None:
        frame = _capture_frame()

    frame_height, frame_width = frame.shape[:2]
    x, y, width, height = _clamp_roi(x, y, width, height, (frame_height, frame_width))

    try:
        set_tracking_template(frame, (x, y, width, height))
    except ValueError as exc:
        reset_tracking()
        return jsonify({"success": False, "message": str(exc)}), 400

    return jsonify({
        "success": True,
        "roi": {"x": x, "y": y, "width": width, "height": height},
    })


@app.route("/tracking/clear", methods=["POST"])
def tracking_clear():
    reset_tracking()
    return jsonify({"success": True})


@app.route("/capture", methods=["POST"])
def capture():
    with frame_lock:
        frame = None if latest_frame is None else latest_frame.copy()

    if frame is None:
        frame = _capture_frame()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{timestamp}.jpg"
    filepath = CAPTURE_DIR / filename

    success = cv2.imwrite(str(filepath), frame)
    if not success:
        return jsonify({"success": False, "message": "Failed to write image."}), 500

    return jsonify({
        "success": True,
        "filename": filename,
        "url": url_for("get_capture", filename=filename),
    })


@app.route("/captures/<path:filename>")
def get_capture(filename):
    return send_from_directory(CAPTURE_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)