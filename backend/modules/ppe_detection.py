"""
AI Smart Factory — PPE Detection System
=========================================
Streamlit app that uses the webcam to detect whether employees are wearing:
  • Safety Helmet / Hard Hat
  • Safety Glasses / Goggles / Sunglasses

Detection engine: YOLOv8 (ultralytics) for person + head detection,
                  + OpenCV Haar cascades as fallback for glasses.

If a person is detected without helmet or glasses, an alert is shown
with a timestamp and logged to SQLite.

Dependencies
------------
    pip install streamlit opencv-python ultralytics pandas Pillow

Run
---
    streamlit run ppe_detection.py
"""

import streamlit as st
import cv2
import os
import sqlite3
import base64
import time
import numpy as np
from datetime import datetime, date
from io import BytesIO

import pandas as pd
from PIL import Image

# ── Optional: ultralytics YOLOv8 ──────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ═══════════════════════════════════════════════════════════
#  CONSTANTS & PATHS
# ═══════════════════════════════════════════════════════════

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DB_PATH        = os.path.join(BASE_DIR, "factory.db")
HAAR_DIR       = cv2.data.haarcascades          # built-in OpenCV cascades
EYE_CASCADE    = os.path.join(HAAR_DIR, "haarcascade_eye.xml")
FACE_CASCADE   = os.path.join(HAAR_DIR, "haarcascade_frontalface_default.xml")
PROFILE_CASCADE= os.path.join(HAAR_DIR, "haarcascade_profileface.xml")

# YOLOv8n — smallest/fastest model, auto-downloaded on first run
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

# Detection thresholds
CONF_THRESHOLD  = 0.45   # YOLO confidence
HELMET_IOU      = 0.50
FRAME_SKIP      = 3      # run detection every N frames (performance)

# COCO class IDs used for person detection
PERSON_CLASS    = 0

# Colour palette (BGR for OpenCV, hex for HTML)
C_GREEN  = (15, 184, 164)
C_RED    = (50,  43, 208)
C_AMBER  = (16, 125, 201)
C_WHITE  = (255,255,255)

# ═══════════════════════════════════════════════════════════
#  DATABASE
# ═══════════════════════════════════════════════════════════

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS ppe_violations (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT NOT NULL,
                time        TEXT NOT NULL,
                person_id   TEXT DEFAULT 'Unknown',
                helmet      INTEGER DEFAULT 0,
                glasses     INTEGER DEFAULT 0,
                violation   TEXT,
                frame_no    INTEGER
            );
        """)


init_db()


def log_violation(person_id: str, helmet: bool, glasses: bool,
                  frame_no: int, violation_text: str):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO ppe_violations
               (date, time, person_id, helmet, glasses, violation, frame_no)
               VALUES (?,?,?,?,?,?,?)""",
            (date.today().isoformat(),
             datetime.now().strftime("%H:%M:%S"),
             person_id,
             int(helmet), int(glasses),
             violation_text, frame_no))


def get_violations(limit: int = 200) -> pd.DataFrame:
    with get_conn() as conn:
        df = pd.read_sql_query(
            f"SELECT * FROM ppe_violations ORDER BY id DESC LIMIT {limit}",
            conn)
    return df


def today_violation_count() -> int:
    today = date.today().isoformat()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as c FROM ppe_violations WHERE date=?", (today,)
        ).fetchone()
    return row["c"] if row else 0


# ═══════════════════════════════════════════════════════════
#  DETECTION ENGINE
# ═══════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading YOLO model…")
def load_yolo():
    if not YOLO_AVAILABLE:
        return None
    model = YOLO(YOLO_MODEL_PATH)   # downloads yolov8n.pt on first run (~6 MB)
    return model


@st.cache_resource(show_spinner=False)
def load_cascades():
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE)
    eye_cascade  = cv2.CascadeClassifier(EYE_CASCADE)
    return face_cascade, eye_cascade


def detect_ppe_in_frame(frame_bgr, yolo_model, face_casc, eye_casc,
                        check_helmet: bool, check_glasses: bool,
                        frame_no: int):
    """
    Run PPE detection on a single BGR frame.

    Strategy:
      1. Use YOLO to find person bounding boxes.
      2. For each person ROI, use Haar cascade to find face + head region.
      3. Helmet heuristic: check if there is a significant non-skin-color
         region above the face bounding box (helmet occupies the top-head area).
      4. Glasses heuristic: check eye region for glasses frames using
         edge density (glasses create strong horizontal edges near eyes).

    Returns:
        annotated_frame (BGR ndarray)
        detections: list of dicts with keys:
            person_id, helmet_ok, glasses_ok, violation, bbox
        summary: dict  {helmet_violations, glasses_violations, persons}
    """
    h_frame, w_frame = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()
    detections = []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # ── 1. Find person regions ────────────────────────────
    person_boxes = []

    if yolo_model is not None:
        results = yolo_model(frame_bgr, conf=CONF_THRESHOLD, verbose=False)[0]
        for box in results.boxes:
            cls = int(box.cls[0])
            if cls == PERSON_CLASS:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_boxes.append((x1, y1, x2, y2))
    else:
        # Fallback: treat the whole frame as one person region
        person_boxes = [(0, 0, w_frame, h_frame)]

    if not person_boxes:
        # No person detected — try full frame
        person_boxes = [(0, 0, w_frame, h_frame)]

    # ── 2. For each person, analyse head region ────────────
    for pidx, (px1, py1, px2, py2) in enumerate(person_boxes):
        person_id = f"Person {pidx+1}"

        # Head region = top 40% of person bounding box
        head_h    = int((py2 - py1) * 0.40)
        hx1, hy1  = px1, py1
        hx2, hy2  = px2, py1 + head_h
        # Clamp
        hx1 = max(0, hx1); hy1 = max(0, hy1)
        hx2 = min(w_frame, hx2); hy2 = min(h_frame, hy2)

        head_roi_bgr  = frame_bgr[hy1:hy2, hx1:hx2]
        head_roi_gray = gray[hy1:hy2, hx1:hx2]

        if head_roi_bgr.size == 0:
            continue

        # ── 3. Helmet detection ───────────────────────────
        helmet_ok = True   # optimistic default
        if check_helmet:
            helmet_ok = _detect_helmet(head_roi_bgr, head_roi_gray)

        # ── 4. Glasses detection ──────────────────────────
        glasses_ok = True
        if check_glasses:
            # Use slightly larger region for face/eye detection
            face_h  = int((py2 - py1) * 0.55)
            froi_y2 = min(h_frame, py1 + face_h)
            face_roi_gray = gray[py1:froi_y2, px1:px2]
            glasses_ok = _detect_glasses(face_roi_gray, eye_casc)

        # ── 5. Build violation text ────────────────────────
        violations = []
        if check_helmet  and not helmet_ok:  violations.append("No Helmet")
        if check_glasses and not glasses_ok: violations.append("No Glasses")
        violation_text = " | ".join(violations) if violations else "OK"
        is_violation   = len(violations) > 0

        detections.append({
            "person_id":  person_id,
            "helmet_ok":  helmet_ok,
            "glasses_ok": glasses_ok,
            "violation":  violation_text,
            "bbox":       (px1, py1, px2, py2),
            "head_bbox":  (hx1, hy1, hx2, hy2),
        })

        # ── 6. Draw annotations ───────────────────────────
        box_color = C_RED if is_violation else C_GREEN
        label_bg  = (50, 43, 208) if is_violation else (15, 184, 164)

        # Person bounding box
        cv2.rectangle(annotated, (px1, py1), (px2, py2), box_color, 2)

        # Helmet box (top head region)
        helm_clr = C_GREEN if helmet_ok else C_RED
        cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), helm_clr, 1)

        # Label strip
        label_lines = [person_id]
        if check_helmet:
            label_lines.append("✓ Helmet" if helmet_ok else "✗ Helmet MISSING")
        if check_glasses:
            label_lines.append("✓ Glasses" if glasses_ok else "✗ Glasses MISSING")

        lh = 18
        label_y = max(hy1 - len(label_lines) * lh - 6, 0)
        for i, line in enumerate(label_lines):
            y0 = label_y + i * lh
            y1_txt = y0 + lh
            # Background rect
            cv2.rectangle(annotated, (px1, y0), (px1 + 200, y1_txt), label_bg, -1)
            cv2.putText(annotated, line,
                        (px1 + 4, y1_txt - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        C_WHITE, 1, cv2.LINE_AA)

        # Alert overlay if violation
        if is_violation:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (px1, py1), (px2, py2), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)
            cv2.putText(annotated, "⚠ PPE VIOLATION",
                        (px1 + 4, py2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 2, cv2.LINE_AA)

    # ── Corner brackets (SCADA style) ──────────────────────
    blen, bthk, bcol = 28, 3, (15, 184, 164)
    for (x, y, dx, dy) in [(0,0,1,1),(w_frame,0,-1,1),(0,h_frame,1,-1),(w_frame,h_frame,-1,-1)]:
        cv2.line(annotated, (x,y), (x+dx*blen,y), bcol, bthk)
        cv2.line(annotated, (x,y), (x,y+dy*blen), bcol, bthk)

    # Timestamp + frame counter
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(annotated, f"PPE SCAN  {ts}  |  Frame {frame_no}",
                (8, h_frame - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

    # REC dot
    cv2.circle(annotated, (w_frame - 18, 16), 6, (0, 0, 255), -1)
    cv2.putText(annotated, "REC", (w_frame - 52, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,255), 1)

    summary = {
        "persons":           len(detections),
        "helmet_violations": sum(1 for d in detections if not d["helmet_ok"] and check_helmet),
        "glasses_violations":sum(1 for d in detections if not d["glasses_ok"] and check_glasses),
    }

    return annotated, detections, summary


# ── Helmet heuristic ──────────────────────────────────────

def _detect_helmet(head_roi_bgr, head_roi_gray):
    """
    Heuristic: a safety helmet covers the top of the head with
    a hard, often brightly-coloured or distinctly-edged surface.

    We check:
      A) Whether the top quarter of the head ROI has a dominant
         non-skin colour (yellow, red, white, orange, blue helmets).
      B) Whether there are strong horizontal edges (helmet brim).

    Returns True if helmet is likely present.
    """
    if head_roi_bgr.size == 0:
        return True   # can't determine, assume OK

    h, w = head_roi_bgr.shape[:2]
    # Top 35% of head = where helmet sits
    top_h  = max(1, int(h * 0.35))
    top_roi = head_roi_bgr[:top_h, :]
    if top_roi.size == 0:
        return True

    # Convert to HSV for colour analysis
    hsv = cv2.cvtColor(top_roi, cv2.COLOR_BGR2HSV)

    # ── Skin colour mask (exclude skin pixels) ──
    # Skin in HSV: H 0-25 or 165-180, S 30-170, V 80-255
    skin_lower1 = np.array([0,  30, 80],  dtype=np.uint8)
    skin_upper1 = np.array([25, 170,255], dtype=np.uint8)
    skin_lower2 = np.array([165,30, 80],  dtype=np.uint8)
    skin_upper2 = np.array([180,170,255], dtype=np.uint8)
    skin_mask   = cv2.inRange(hsv, skin_lower1, skin_upper1) | \
                  cv2.inRange(hsv, skin_lower2, skin_upper2)
    non_skin_ratio = 1.0 - (np.sum(skin_mask > 0) / max(skin_mask.size, 1))

    # ── Edge strength ── (helmet brim creates strong edges)
    edges = cv2.Canny(head_roi_gray[:top_h, :], 60, 150)
    edge_density = np.sum(edges > 0) / max(edges.size, 1)

    # Helmet likely if: plenty of non-skin pixels OR strong edges at top
    helmet_present = (non_skin_ratio > 0.35) or (edge_density > 0.08)
    return helmet_present


# ── Glasses heuristic ────────────────────────────────────

def _detect_glasses(face_roi_gray, eye_casc):
    """
    Heuristic: safety glasses/goggles create distinctive horizontal
    edges around the eye area. We also check for eye cascade detections.

    Returns True if glasses are likely present.
    """
    if face_roi_gray.size == 0:
        return True

    h, w = face_roi_gray.shape[:2]

    # Eye region: roughly 25%–60% vertical of face
    eye_y1 = max(0, int(h * 0.25))
    eye_y2 = min(h, int(h * 0.60))
    eye_roi = face_roi_gray[eye_y1:eye_y2, :]

    if eye_roi.size == 0:
        return True

    # Edge density in eye region — glasses frames = dense horizontal edges
    edges = cv2.Canny(eye_roi, 40, 120)
    edge_density = np.sum(edges > 0) / max(edges.size, 1)

    # Detect eyes using cascade
    eyes = eye_casc.detectMultiScale(
        eye_roi,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(12, 12)
    )
    eyes_found = len(eyes) >= 1

    # Glasses frames typically show as dense rectangular edges
    # High edge density near eyes → glasses frames present
    glasses_present = edge_density > 0.06 or eyes_found
    return glasses_present


# ═══════════════════════════════════════════════════════════
#  PAGE CONFIG & CSS
# ═══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PPE Detection — AI Smart Factory",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] { background: #f0f5fa; }
[data-testid="stSidebar"]          { background: #ffffff; border-right: 1px solid #d3e2ef; }
[data-testid="stAppViewContainer"] * { color: #0b1d2e; }

h1,h2,h3 { font-family: 'Syne','Segoe UI',sans-serif; color: #0b1d2e; }
p, li, span, div { color: #0b1d2e; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; }

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: #fff; border: 1px solid #d3e2ef; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 2px 10px rgba(11,29,46,.06);
}
[data-testid="metric-container"] label {
    font-size: .7rem !important; letter-spacing: .08em;
    text-transform: uppercase; color: #6788a0 !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 2rem !important; font-weight: 700; color: #0b1d2e !important;
}

/* ── Cards ── */
.ppe-card {
    background: #fff; border: 1px solid #d3e2ef; border-radius: 16px;
    padding: 18px 20px; margin-bottom: 12px;
    box-shadow: 0 2px 12px rgba(11,29,46,.07);
}
.ppe-card h4 { margin: 0 0 4px; font-size: .88rem; color: #0b1d2e; }
.ppe-card p  { margin: 2px 0; font-size: .8rem; color: #2e4b63; }

/* ── Alert / violation card ── */
.violation-card {
    background: #fde9ed; border: 1px solid rgba(208,43,74,.35);
    border-left: 4px solid #d02b4a;
    border-radius: 12px; padding: 14px 18px;
    margin-bottom: 8px;
    display: flex; align-items: flex-start; gap: 12px;
}
.ok-card {
    background: #e0f4f1; border: 1px solid #c2ebe5;
    border-left: 4px solid #0d8c7e;
    border-radius: 12px; padding: 14px 18px;
    margin-bottom: 8px;
    display: flex; align-items: flex-start; gap: 12px;
}
.vc-icon { font-size: 1.3rem; flex-shrink: 0; }
.vc-body h4 { margin: 0 0 3px; font-size: .9rem; }
.vc-body p  { margin: 0; font-size: .78rem; }
.violation-card .vc-body h4 { color: #d02b4a !important; }
.violation-card .vc-body p  { color: #8b1a2e !important; }
.ok-card .vc-body h4        { color: #0d8c7e !important; }
.ok-card .vc-body p         { color: #065f52 !important; }

/* ── Status badges ── */
.badge {
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: .66rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: .06em;
}
.badge-ok      { background:#e0f4f1; color:#0d8c7e !important; border:1px solid #c2ebe5; }
.badge-fail    { background:#fde9ed; color:#d02b4a !important; border:1px solid rgba(208,43,74,.3); }
.badge-warn    { background:#fef3e0; color:#c97d10 !important; border:1px solid rgba(201,125,16,.3); }
.badge-live    { background:#e0f4f1; color:#0d8c7e !important; border:1px solid #c2ebe5; animation: pulse-badge 1.4s ease-in-out infinite; }
@keyframes pulse-badge { 0%,100%{opacity:1} 50%{opacity:.55} }

/* ── Banners ── */
.banner {
    padding: 12px 18px; border-radius: 12px; font-size: .88rem;
    font-weight: 500; margin: 8px 0; display: flex; align-items: center; gap: 10px;
}
.banner-success { background:#e0f4f1; color:#0d8c7e !important; border:1px solid #c2ebe5; }
.banner-warn    { background:#fef3e0; color:#c97d10 !important; border:1px solid rgba(201,125,16,.3); }
.banner-info    { background:#ddeef9; color:#1a6db8 !important; border:1px solid rgba(26,109,184,.3); }
.banner-error   { background:#fde9ed; color:#d02b4a !important; border:1px solid rgba(208,43,74,.3); }

/* ── Section header ── */
.sec-hdr {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 10px; margin-bottom: 16px; border-bottom: 1.5px solid #d3e2ef;
}
.sec-hdr-icon {
    width: 34px; height: 34px; border-radius: 8px;
    background: linear-gradient(135deg,#0d8c7e,#1a6db8);
    display: flex; align-items: center; justify-content: center; font-size: 1rem; color: #fff !important;
}
.sec-hdr h3 { margin: 0; font-size: 1rem; color: #0b1d2e !important; }
.sec-hdr p  { margin: 0; font-size: .74rem; color: #6788a0 !important; }

/* ── Live feed styling ── */
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid #d3e2ef; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid #d3e2ef; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: #b8ccdf; border-radius: 3px; }
</style>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&display=swap" rel="stylesheet"/>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════

def banner(msg: str, kind: str = "info"):
    icons = {"success":"✅","warn":"⚠️","info":"ℹ️","error":"❌"}
    st.markdown(
        f'<div class="banner banner-{kind}">{icons.get(kind,"ℹ️")} {msg}</div>',
        unsafe_allow_html=True)


def section_header(icon: str, title: str, sub: str = ""):
    st.markdown(f"""
    <div class="sec-hdr">
        <div class="sec-hdr-icon">{icon}</div>
        <div><h3>{title}</h3>{"<p>"+sub+"</p>" if sub else ""}</div>
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════

for k, v in {
    "page":            "monitor",
    "cam_running":     False,
    "violations_live": [],     # list of dicts for this session
    "session_ok":      0,
    "session_violations": 0,
    "frame_counter":   0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;padding:10px 0 20px;">
        <div style="width:42px;height:42px;border-radius:12px;
                    background:linear-gradient(135deg,#0d8c7e,#1a6db8);
                    display:flex;align-items:center;justify-content:center;font-size:1.3rem;">🏭</div>
        <div>
            <div style="font-weight:800;font-size:.95rem;font-family:'Syne',sans-serif;
                        color:#0b1d2e;">AI Smart Factory</div>
            <div style="font-size:.72rem;color:#6788a0;">PPE Detection Module</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    nav = {
        "monitor":    ("🎯", "Live Monitor"),
        "violations": ("⚠️", "Violation Log"),
        "settings":   ("⚙️", "Settings"),
    }
    for key, (icon, label) in nav.items():
        is_active = st.session_state.page == key
        if st.button(f"{icon}  {label}", key=f"nav_{key}",
                     use_container_width=True,
                     type="primary" if is_active else "secondary"):
            st.session_state.page = key
            st.rerun()

    st.markdown("---")

    # Live stats in sidebar
    today_v = today_violation_count()
    sess_v  = st.session_state.session_violations
    sess_ok = st.session_state.session_ok

    st.markdown(f"""
    <div style="background:#fff;border:1px solid #d3e2ef;border-radius:12px;padding:14px;">
        <div style="font-weight:700;font-size:.8rem;color:#0b1d2e;margin-bottom:10px;">
            📊 Session Stats
        </div>
        <div style="display:flex;justify-content:space-between;padding:4px 0;font-size:.82rem;border-bottom:1px solid #eef4fa;">
            <span style="color:#6788a0;">Today's Violations</span>
            <b style="color:{'#d02b4a' if today_v > 0 else '#0d8c7e'};">{today_v}</b>
        </div>
        <div style="display:flex;justify-content:space-between;padding:4px 0;font-size:.82rem;border-bottom:1px solid #eef4fa;">
            <span style="color:#6788a0;">This Session — OK</span>
            <b style="color:#0d8c7e;">{sess_ok}</b>
        </div>
        <div style="display:flex;justify-content:space-between;padding:4px 0;font-size:.82rem;">
            <span style="color:#6788a0;">This Session — Alerts</span>
            <b style="color:{'#d02b4a' if sess_v > 0 else '#0b1d2e'};">{sess_v}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not YOLO_AVAILABLE:
        st.markdown("---")
        st.warning(
            "⚠️ `ultralytics` not installed.\n\n"
            "Running in **Cascade-only mode** (full-frame analysis).\n\n"
            "`pip install ultralytics`")


# ═══════════════════════════════════════════════════════════
#  PAGE: LIVE MONITOR
# ═══════════════════════════════════════════════════════════

if st.session_state.page == "monitor":

    section_header("🎯", "Live PPE Monitor",
                   "Real-time helmet and safety glasses detection via webcam")

    # ── Settings row ────────────────────────────────────────
    set_col1, set_col2, set_col3, set_col4 = st.columns([1, 1, 1, 1.5])
    with set_col1:
        check_helmet  = st.toggle("🪖 Check Helmet",  value=True)
    with set_col2:
        check_glasses = st.toggle("🥽 Check Glasses", value=True)
    with set_col3:
        frame_skip = st.selectbox("Detect every N frames", [1, 2, 3, 5, 8], index=2)
    with set_col4:
        run_camera = st.toggle("▶ Start Camera", value=False, key="ppe_cam_toggle")

    st.markdown("")

    # ── Main layout: camera | alert panel ───────────────────
    cam_col, alert_col = st.columns([1.5, 1], gap="large")

    # ── PRE-LOAD models ──────────────────────────────────────
    yolo_model = load_yolo()
    face_casc, eye_casc = load_cascades()

    if run_camera:
        # Camera is ON
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            banner("Cannot open camera. Check device connection.", "error")
            st.stop()

        frame_ph    = cam_col.empty()
        status_ph   = cam_col.empty()
        alert_ph    = alert_col.empty()

        stop_btn = st.button("⏹ Stop Camera", key="ppe_stop")

        frame_counter = 0
        last_detections = []
        last_summary    = {"persons": 0, "helmet_violations": 0, "glasses_violations": 0}

        while not stop_btn:
            ret, frame = cam.read()
            if not ret:
                banner("Camera read failed.", "error")
                break

            frame_counter += 1

            # ── Run detection every N frames ─────────────
            if frame_counter % frame_skip == 0:
                annotated, last_detections, last_summary = detect_ppe_in_frame(
                    frame, yolo_model, face_casc, eye_casc,
                    check_helmet, check_glasses, frame_counter)

                # ── Log violations to DB (once per detection batch) ──
                for det in last_detections:
                    if det["violation"] != "OK":
                        log_violation(
                            det["person_id"],
                            det["helmet_ok"],
                            det["glasses_ok"],
                            frame_counter,
                            det["violation"])
                        st.session_state.session_violations += 1

                        # Add to live feed
                        st.session_state.violations_live.insert(0, {
                            "person":    det["person_id"],
                            "violation": det["violation"],
                            "time":      datetime.now().strftime("%H:%M:%S"),
                            "helmet_ok": det["helmet_ok"],
                            "glasses_ok":det["glasses_ok"],
                        })
                        if len(st.session_state.violations_live) > 20:
                            st.session_state.violations_live.pop()
                    else:
                        st.session_state.session_ok += 1
            else:
                # Just redraw last annotation on unskipped frames
                annotated = frame.copy()

            # Show frame
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_ph.image(rgb, use_container_width=True)

            # Status bar
            persons   = last_summary["persons"]
            helm_v    = last_summary["helmet_violations"]
            glass_v   = last_summary["glasses_violations"]
            total_v   = helm_v + glass_v
            status_ph.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:space-between;
                        background:#fff;border:1px solid #d3e2ef;border-radius:10px;
                        padding:8px 16px;margin-top:6px;">
                <span style="font-size:.78rem;color:#6788a0;">
                    🎯 LIVE &nbsp;·&nbsp; Frame <b style="color:#0b1d2e;">{frame_counter}</b>
                    &nbsp;·&nbsp; {datetime.now().strftime("%H:%M:%S")}
                </span>
                <span style="font-size:.78rem;color:#6788a0;">
                    Persons: <b style="color:#0b1d2e;">{persons}</b>
                    &nbsp;·&nbsp; Violations: <b style="color:{'#d02b4a' if total_v > 0 else '#0d8c7e'};">{total_v}</b>
                </span>
            </div>
            """, unsafe_allow_html=True)

            # ── Alert panel ──────────────────────────────
            if last_detections:
                cards_html = ""
                for det in last_detections:
                    is_viol  = det["violation"] != "OK"
                    card_cls = "violation-card" if is_viol else "ok-card"
                    icon     = "🚨" if is_viol else "✅"

                    helm_badge  = '<span class="badge badge-ok">✓ Helmet</span>' \
                                  if det["helmet_ok"] else \
                                  '<span class="badge badge-fail">✗ Helmet</span>'
                    glass_badge = '<span class="badge badge-ok">✓ Glasses</span>' \
                                  if det["glasses_ok"] else \
                                  '<span class="badge badge-fail">✗ Glasses</span>'

                    msg = det["violation"] if is_viol else "All PPE compliant"

                    cards_html += f"""
                    <div class="{card_cls}">
                        <div class="vc-icon">{icon}</div>
                        <div class="vc-body">
                            <h4>{det['person_id']}</h4>
                            <p>{msg}</p>
                            <div style="margin-top:6px;display:flex;gap:6px;">
                                {helm_badge if check_helmet else ''}
                                {glass_badge if check_glasses else ''}
                            </div>
                        </div>
                    </div>"""

                alert_ph.markdown(f"""
                <div style="background:#fff;border:1px solid #d3e2ef;border-radius:14px;padding:16px;">
                    <div style="font-weight:700;font-size:.85rem;color:#0b1d2e;margin-bottom:10px;">
                        🔍 Current Detections
                    </div>
                    {cards_html}
                </div>
                """, unsafe_allow_html=True)

        cam.release()

    else:
        # Camera OFF placeholder
        with cam_col:
            st.markdown("""
            <div style="background:#fff;border:1px solid #d3e2ef;border-radius:16px;
                        padding:64px 24px;text-align:center;">
                <div style="font-size:3.5rem;margin-bottom:12px;opacity:.25;">🪖</div>
                <div style="font-weight:700;color:#6788a0;letter-spacing:.1em;
                            text-transform:uppercase;font-size:.85rem;">PPE Camera Offline</div>
                <div style="font-size:.8rem;color:#9ab4c8;margin-top:6px;">
                    Toggle "Start Camera" above to begin monitoring
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Recent violations panel when camera is off
        with alert_col:
            section_header("⚠️", "Live Alerts", "Violations detected this session")

            if st.session_state.violations_live:
                for v in st.session_state.violations_live[:8]:
                    helm_badge  = '<span class="badge badge-ok">✓ Helmet</span>' \
                                  if v.get("helmet_ok", True) else \
                                  '<span class="badge badge-fail">✗ Helmet</span>'
                    glass_badge = '<span class="badge badge-ok">✓ Glasses</span>' \
                                  if v.get("glasses_ok", True) else \
                                  '<span class="badge badge-fail">✗ Glasses</span>'
                    st.markdown(f"""
                    <div class="violation-card">
                        <div class="vc-icon">🚨</div>
                        <div class="vc-body">
                            <h4>{v['person']} — {v['violation']}</h4>
                            <p>⏱ {v['time']}</p>
                            <div style="margin-top:5px;display:flex;gap:5px;">
                                {helm_badge}{glass_badge}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align:center;padding:32px 16px;color:#9ab4c8;font-size:.85rem;">
                    No violations detected yet this session.
                </div>
                """, unsafe_allow_html=True)

    # ── KPI summary row ─────────────────────────────────────
    st.markdown("")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🚨 Today's Violations",   today_violation_count())
    k2.metric("✅ Session — OK Checks",  st.session_state.session_ok)
    k3.metric("❌ Session — Violations", st.session_state.session_violations)

    db_df = get_violations(limit=1000)
    total_db = len(db_df)
    k4.metric("📁 Total Logged",         total_db)

    # ── How it works info ───────────────────────────────────
    st.markdown("")
    with st.expander("ℹ️ How the detection works"):
        st.markdown("""
        **Detection Pipeline:**

        1. **Person Detection** — YOLOv8 (if installed) identifies each person in the frame.
           Without YOLO, the full frame is treated as one person region.

        2. **Helmet Detection** — The top 35% of each person's bounding box (where a helmet
           would sit) is analysed for:
           - Non-skin colour pixels (yellow, white, orange, red, blue helmets)
           - Strong horizontal edge density (helmet brim)

        3. **Glasses Detection** — The eye region (25–60% of the face height) is checked for:
           - Dense edge patterns (glasses frames create strong edges)
           - Eye cascade detection (glasses modify how eyes appear to the cascade)

        4. **Alerts** — If a violation is detected, an overlay is drawn on the video,
           the event is logged to SQLite with timestamp, and an alert card appears.

        **For best results:**
        - Good, even lighting
        - Camera at approximately face/head height
        - Workers facing the camera
        - Install `ultralytics` for full-body person detection: `pip install ultralytics`
        """)


# ═══════════════════════════════════════════════════════════
#  PAGE: VIOLATION LOG
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "violations":

    section_header("⚠️", "PPE Violation Log", "Historical violations detected by the system")

    df = get_violations(limit=500)

    if df.empty:
        banner("No violations recorded yet. Start the live monitor to begin tracking.", "info")
    else:
        # Summary metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Violations",        len(df))
        m2.metric("Helmet Violations",        int(df["helmet"].eq(0).sum()))
        m3.metric("Glasses Violations",       int(df["glasses"].eq(0).sum()))
        m4.metric("Today's Violations",       int(df[df["date"] == date.today().isoformat()].shape[0]))

        st.markdown("")

        # Filters
        col1, col2, col3 = st.columns([1.2, 1.2, 1.5])
        with col1:
            date_f = st.date_input("Filter by date", value=None, key="viol_date")
        with col2:
            vtype  = st.selectbox("Violation type",
                                   ["All","No Helmet","No Glasses","No Helmet | No Glasses"],
                                   label_visibility="collapsed")
        with col3:
            search = st.text_input("Search person", placeholder="Person ID…",
                                   label_visibility="collapsed")

        fdf = df.copy()
        if date_f:
            fdf = fdf[fdf["date"] == str(date_f)]
        if vtype != "All":
            fdf = fdf[fdf["violation"].str.contains(vtype.replace("No ",""), case=False, na=False)]
        if search:
            fdf = fdf[fdf["person_id"].str.contains(search, case=False, na=False)]

        st.caption(f"Showing {len(fdf)} of {len(df)} records")
        st.dataframe(
            fdf.rename(columns={
                "id":"ID","date":"Date","time":"Time",
                "person_id":"Person","helmet":"Helmet OK",
                "glasses":"Glasses OK","violation":"Violation",
                "frame_no":"Frame #"}),
            use_container_width=True, hide_index=True)

        st.markdown("")
        csv_b = fdf.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            data=csv_b,
            file_name=f"ppe_violations_{date.today()}.csv",
            mime="text/csv",
            type="primary")

        # Clear log
        st.markdown("---")
        with st.expander("⚠️ Clear Violation Log (Danger Zone)"):
            if st.button("🗑️ Delete All Violation Records", type="primary"):
                with get_conn() as conn:
                    conn.execute("DELETE FROM ppe_violations")
                banner("All violation records deleted.", "warn")
                st.rerun()


# ═══════════════════════════════════════════════════════════
#  PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "settings":

    section_header("⚙️", "Detection Settings", "Configure the PPE detection engine")

    st.markdown("""
    <div class="ppe-card">
        <h4>🤖 Detection Engine</h4>
        <p>The system uses two complementary detection approaches:</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="ppe-card">
            <h4>🔬 YOLOv8 Person Detection</h4>
            <p>Identifies individual people in the frame and creates per-person bounding boxes for analysis.</p>
            <p><b>Status:</b></p>
        </div>
        """, unsafe_allow_html=True)
        if YOLO_AVAILABLE:
            st.markdown('<span class="badge badge-ok">✓ Installed & Active</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge badge-fail">✗ Not Installed</span>', unsafe_allow_html=True)
            st.code("pip install ultralytics", language="bash")

    with col2:
        st.markdown("""
        <div class="ppe-card">
            <h4>👁️ OpenCV Cascade Analysis</h4>
            <p>Haar cascade classifiers detect face and eye regions for glasses analysis. Always active as fallback.</p>
            <p><b>Status:</b></p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<span class="badge badge-ok">✓ Always Active</span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("#### 📋 Detection Thresholds")
    st.markdown(f"""
    <div class="ppe-card">
        <p>🎯 YOLO Confidence threshold: <b>{CONF_THRESHOLD}</b></p>
        <p>🎯 Person class ID (COCO): <b>{PERSON_CLASS}</b></p>
        <p>📁 Dataset directory: <b>{DATASET_DIR}</b></p>
        <p>🗄️ Database path: <b>{DB_PATH}</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 💡 Tips for Better Detection")
    st.markdown("""
    <div class="ppe-card">
        <p>• <b>Lighting:</b> Ensure the camera area is well-lit. Avoid strong backlighting.</p>
        <p>• <b>Camera angle:</b> Position the camera at head height, facing the entrance/work area.</p>
        <p>• <b>Distance:</b> Best results when workers are 0.5m–3m from the camera.</p>
        <p>• <b>Helmet colours:</b> Works best with brightly coloured helmets (yellow, orange, red, white, blue).</p>
        <p>• <b>Glasses:</b> Works best with clearly framed safety glasses or goggles.</p>
        <p>• <b>Performance:</b> Increase "Detect every N frames" if the feed is slow.</p>
        <p>• <b>YOLOv8:</b> Installing ultralytics significantly improves per-person detection accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🧹 Session")
    if st.button("🔄 Reset Session Counters"):
        st.session_state.session_ok         = 0
        st.session_state.session_violations = 0
        st.session_state.violations_live    = []
        banner("Session counters reset.", "success")
        st.rerun()