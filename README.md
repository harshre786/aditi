# Pushup Counter (OpenCV + MediaPipe + Streamlit)

Count pushups from an uploaded video using MediaPipe Pose and OpenCV, with a real-time annotated display that shows landmarks, elbow angles, stage transitions, and total reps.

## Features

- Upload a video file and play it back with real-time overlays
- Pushup rep counting using elbow angle thresholds and basic form checks
- Adjustable thresholds and detection/tracking confidences
- Live metrics: current stage (up/down), angles, rep count

## Requirements

- Python 3.9+

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the provided local URL in your browser, upload a video, and click Start.

## Notes

- For best results, use videos with a clear side view of the person doing pushups.
- The counting logic looks at both elbows and uses the minimum elbow angle to be conservative, along with a simple torso-straightness check.
- Thresholds can be tuned in the sidebar.
