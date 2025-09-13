import math
import tempfile
import time
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st


st.set_page_config(page_title="Pushup Counter", layout="wide")


# -------- Utilities -------- #
def compute_angle(point_a: Tuple[int, int], point_b: Tuple[int, int], point_c: Tuple[int, int]) -> float:
    """
    Compute the angle (in degrees) formed at point_b by segments BA and BC.
    Returns angle in [0, 180].
    """
    ax, ay = point_a
    bx, by = point_b
    cx, cy = point_c

    vector_ba = np.array([ax - bx, ay - by], dtype=np.float32)
    vector_bc = np.array([cx - bx, cy - by], dtype=np.float32)

    dot_product = float(np.dot(vector_ba, vector_bc))
    magnitude = float(np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc))
    if magnitude == 0:
        return 0.0
    # Clip for numerical stability
    cosine_angle = max(min(dot_product / magnitude, 1.0), -1.0)
    angle_radians = math.acos(cosine_angle)
    angle_degrees = math.degrees(angle_radians)
    return angle_degrees


def normalized_to_pixel_coords(
    lm: mp.framework.formats.landmark_pb2.NormalizedLandmark,
    image_width: int,
    image_height: int,
) -> Tuple[int, int]:
    x_px = min(int(lm.x * image_width), image_width - 1)
    y_px = min(int(lm.y * image_height), image_height - 1)
    return x_px, y_px


def safe_get_landmark(
    landmarks: List[mp.framework.formats.landmark_pb2.NormalizedLandmark],
    idx: int,
    image_width: int,
    image_height: int,
) -> Optional[Tuple[int, int]]:
    try:
        return normalized_to_pixel_coords(landmarks[idx], image_width, image_height)
    except Exception:
        return None


def draw_angle_label(
    frame: np.ndarray,
    origin: Tuple[int, int],
    label: str,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> None:
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def ensure_session_state_defaults() -> None:
    if "rep_count" not in st.session_state:
        st.session_state["rep_count"] = 0
    if "stage" not in st.session_state:
        st.session_state["stage"] = "up"
    if "running" not in st.session_state:
        st.session_state["running"] = False


def reset_counter() -> None:
    st.session_state["rep_count"] = 0
    st.session_state["stage"] = "up"


# -------- UI -------- #
ensure_session_state_defaults()

st.title("Pushup Counter")
st.caption(
    "Upload a workout video and count pushups in real time using MediaPipe Pose. "
    "Landmarks, angles, and stage transitions are displayed during playback."
)

with st.sidebar:
    st.header("Controls")
    uploaded_video = st.file_uploader(
        "Upload video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        help="Prefer a side view for more reliable counting.",
    )

    st.subheader("Thresholds")
    up_threshold = st.slider(
        "Up angle threshold (degrees)", min_value=140, max_value=179, value=160, step=1,
        help="Angle above which you are considered 'up'."
    )
    down_threshold = st.slider(
        "Down angle threshold (degrees)", min_value=30, max_value=110, value=70, step=1,
        help="Angle below which you are considered 'down'."
    )
    straight_threshold = st.slider(
        "Straightness threshold (degrees)", min_value=120, max_value=179, value=150, step=1,
        help="Minimum shoulder-hip-ankle angle to accept reps (form check)."
    )

    st.subheader("Model Settings")
    detection_conf = st.slider("Min detection confidence", 0.0, 1.0, 0.6, 0.05)
    tracking_conf = st.slider("Min tracking confidence", 0.0, 1.0, 0.6, 0.05)

    st.subheader("Display")
    show_skeleton = st.checkbox("Show skeleton", value=True)
    show_angles = st.checkbox("Show elbow angles", value=True)
    mirror_view = st.checkbox("Mirror video", value=False)
    sync_to_fps = st.checkbox("Match playback to video FPS", value=True)

    st.divider()
    run_col1, run_col2 = st.columns(2)
    with run_col1:
        start = st.button("Start", type="primary", use_container_width=True)
    with run_col2:
        stop = st.button("Stop", use_container_width=True)
    reset = st.button("Reset counter", use_container_width=True)

if reset:
    reset_counter()

if start:
    st.session_state["running"] = True
if stop:
    st.session_state["running"] = False


video_container = st.empty()
metric_container = st.empty()
progress_container = st.progress(0)


# -------- Processing -------- #
def process_video(temp_path: str) -> None:
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    drawing_spec_landmarks = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
    drawing_spec_connections = mp_drawing.DrawingSpec(color=(0, 140, 255), thickness=2, circle_radius=2)

    cap = cv2.VideoCapture(temp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_delay = 1.0 / max(fps, 1.0)

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=float(detection_conf),
        min_tracking_confidence=float(tracking_conf),
    ) as pose:
        frame_index = 0
        t0 = time.time()
        while st.session_state.get("running", False):
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            if mirror_view:
                frame = cv2.flip(frame, 1)

            image_height, image_width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            left_elbow_angle = None
            right_elbow_angle = None
            min_elbow_angle = None
            straightness_angle_left = None
            straightness_angle_right = None
            straightness_ok = False

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                # Retrieve keypoints
                l_sh = safe_get_landmark(lm, mp_pose.PoseLandmark.LEFT_SHOULDER.value, image_width, image_height)
                l_el = safe_get_landmark(lm, mp_pose.PoseLandmark.LEFT_ELBOW.value, image_width, image_height)
                l_wr = safe_get_landmark(lm, mp_pose.PoseLandmark.LEFT_WRIST.value, image_width, image_height)

                r_sh = safe_get_landmark(lm, mp_pose.PoseLandmark.RIGHT_SHOULDER.value, image_width, image_height)
                r_el = safe_get_landmark(lm, mp_pose.PoseLandmark.RIGHT_ELBOW.value, image_width, image_height)
                r_wr = safe_get_landmark(lm, mp_pose.PoseLandmark.RIGHT_WRIST.value, image_width, image_height)

                l_hip = safe_get_landmark(lm, mp_pose.PoseLandmark.LEFT_HIP.value, image_width, image_height)
                l_ank = safe_get_landmark(lm, mp_pose.PoseLandmark.LEFT_ANKLE.value, image_width, image_height)
                r_hip = safe_get_landmark(lm, mp_pose.PoseLandmark.RIGHT_HIP.value, image_width, image_height)
                r_ank = safe_get_landmark(lm, mp_pose.PoseLandmark.RIGHT_ANKLE.value, image_width, image_height)

                # Elbow angles: shoulder - elbow - wrist
                if l_sh and l_el and l_wr:
                    left_elbow_angle = compute_angle(l_sh, l_el, l_wr)
                if r_sh and r_el and r_wr:
                    right_elbow_angle = compute_angle(r_sh, r_el, r_wr)

                elbow_angles = [a for a in [left_elbow_angle, right_elbow_angle] if a is not None]
                if elbow_angles:
                    min_elbow_angle = float(min(elbow_angles))

                # Straightness: shoulder - hip - ankle (both sides), use min for conservative check
                if l_sh and l_hip and l_ank:
                    straightness_angle_left = compute_angle(l_sh, l_hip, l_ank)
                if r_sh and r_hip and r_ank:
                    straightness_angle_right = compute_angle(r_sh, r_hip, r_ank)

                straightness_vals = [a for a in [straightness_angle_left, straightness_angle_right] if a is not None]
                if straightness_vals:
                    straightness_ok = float(min(straightness_vals)) >= float(straight_threshold)

                # Stage and counting logic
                if min_elbow_angle is not None and straightness_ok:
                    if min_elbow_angle <= float(down_threshold):
                        st.session_state["stage"] = "down"
                    if min_elbow_angle >= float(up_threshold) and st.session_state.get("stage") == "down":
                        st.session_state["stage"] = "up"
                        st.session_state["rep_count"] += 1

                # Drawing
                if show_skeleton:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=drawing_spec_landmarks,
                        connection_drawing_spec=drawing_spec_connections,
                    )

                if show_angles:
                    if l_el and left_elbow_angle is not None:
                        draw_angle_label(frame, (l_el[0] + 8, l_el[1] - 8), f"L: {int(left_elbow_angle)}°")
                    if r_el and right_elbow_angle is not None:
                        draw_angle_label(frame, (r_el[0] + 8, r_el[1] - 8), f"R: {int(right_elbow_angle)}°")

            # HUD
            hud_bg_color = (30, 30, 30)
            hud_text_color = (255, 255, 255)
            hud_height = 38
            cv2.rectangle(frame, (0, 0), (image_width, hud_height), hud_bg_color, thickness=-1)
            info = [
                f"Reps: {st.session_state.get('rep_count', 0)}",
                f"Stage: {st.session_state.get('stage', 'up')}",
            ]
            if min_elbow_angle is not None:
                info.append(f"Angle: {int(min_elbow_angle)}°")
            if straightness_angle_left is not None or straightness_angle_right is not None:
                s_min = None
                if straightness_angle_left is not None and straightness_angle_right is not None:
                    s_min = int(min(straightness_angle_left, straightness_angle_right))
                elif straightness_angle_left is not None:
                    s_min = int(straightness_angle_left)
                elif straightness_angle_right is not None:
                    s_min = int(straightness_angle_right)
                if s_min is not None:
                    info.append(f"Straight: {s_min}°")

            x_cursor = 12
            for text in info:
                cv2.putText(frame, text, (x_cursor, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_text_color, 2, cv2.LINE_AA)
                x_cursor += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] + 18

            # Display
            video_container.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

            # Progress
            if total_frames > 0:
                progress_container.progress(min(frame_index / total_frames, 1.0))

            # Aim to sync to FPS
            if sync_to_fps:
                elapsed = time.time() - t0
                target = frame_index * frame_delay
                remaining = target - elapsed
                if remaining > 0:
                    time.sleep(min(remaining, 0.1))

        cap.release()


# Main flow
if uploaded_video is None:
    st.info("Upload a video to begin.")
else:
    # Persist uploaded content to a temporary file for OpenCV
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_video.read())
        temp_video_path = tmp_file.name

    # Show a frame preview
    cap_preview = cv2.VideoCapture(temp_video_path)
    ok_preview, frame_preview = cap_preview.read()
    cap_preview.release()
    if ok_preview:
        st.image(cv2.cvtColor(frame_preview, cv2.COLOR_BGR2RGB), caption="Preview", use_container_width=True)

    # Run processing loop
    if st.session_state.get("running", False):
        process_video(temp_video_path)
    else:
        st.warning("Click Start in the sidebar to begin processing.")

