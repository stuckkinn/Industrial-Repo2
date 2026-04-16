"""
AI Smart Factory — Attendance System
=====================================
Streamlit face-recognition attendance with:
  • Employee registration (photo capture + details → SQLite)
  • Live recognition against database
  • Attendance log with employee profile display
  • Export to CSV

Dependencies
------------
    pip install streamlit opencv-python deepface pandas Pillow

Run
---
    streamlit run attendance.py
"""

import streamlit as st
import cv2
import os
import sqlite3
import numpy as np
from io import BytesIO
from datetime import datetime, date

import pandas as pd
from PIL import Image
import base64


def _img_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# Try importing DeepFace — graceful fallback
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

# ═══════════════════════════════════════════════════════════
#  CONSTANTS & PATHS
# ═══════════════════════════════════════════════════════════

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR   = os.path.join(BASE_DIR, "dataset")
DB_PATH       = os.path.join(BASE_DIR, "factory.db")
CAPTURE_COUNT = 5

os.makedirs(DATASET_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════
#  DATABASE SETUP
# ═══════════════════════════════════════════════════════════

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS employees (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                emp_id      TEXT UNIQUE NOT NULL,
                name        TEXT NOT NULL,
                department  TEXT,
                designation TEXT,
                phone       TEXT,
                email       TEXT,
                shift       TEXT DEFAULT 'Morning',
                reg_date    TEXT,
                photo_dir   TEXT,
                notes       TEXT
            );
            CREATE TABLE IF NOT EXISTS attendance (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                emp_id      TEXT NOT NULL,
                date        TEXT NOT NULL,
                entry_time  TEXT,
                status      TEXT DEFAULT 'Present',
                confidence  REAL,
                UNIQUE(emp_id, date)
            );
        """)


init_db()

# ═══════════════════════════════════════════════════════════
#  PAGE CONFIG & CSS
# ═══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Attendance — Smart Factory",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: grey; }
[data-testid="stSidebar"]          { background: #ffffff; border-right: 1px solid #d3e2ef; }

/* Force all text in the app to dark by default */
[data-testid="stAppViewContainer"] * { color: white; }

h1,h2,h3 { font-family: 'Syne', 'Segoe UI', sans-serif; color: #0b1d2e; }
p, li, span, div { color: #0b1d2e; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; }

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

.emp-card {
    background: #fff; border: 1px solid #d3e2ef; border-radius: 16px;
    padding: 20px; margin-bottom: 14px;
    box-shadow: 0 2px 12px rgba(11,29,46,.07);
    display: flex; align-items: flex-start; gap: 16px;
}
.emp-avatar {
    width: 64px; height: 64px; border-radius: 50%;
    background: linear-gradient(135deg,#0d8c7e,#1a6db8);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; color: #fff !important; font-weight: 700; flex-shrink: 0;
}
.emp-info h3  { margin: 0 0 4px; font-size: 1.05rem; color: #0b1d2e !important; }
.emp-info p   { margin: 2px 0; font-size: .82rem; color: #2e4b63 !important; }
.emp-badge    {
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: .68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em;
}
.badge-present { background: #e0f4f1; color: #0d8c7e !important; border: 1px solid #c2ebe5; }
.badge-late    { background: #fef3e0; color: #c97d10 !important; border: 1px solid rgba(201,125,16,.3); }
.badge-absent  { background: #fde9ed; color: #d02b4a !important; border: 1px solid rgba(208,43,74,.3); }

.banner {
    padding: 12px 18px; border-radius: 12px; font-size: .88rem;
    font-weight: 500; margin: 10px 0; display: flex; align-items: center; gap: 10px;
}
.banner-success { background:#e0f4f1; color:#0d8c7e !important; border:1px solid #c2ebe5; }
.banner-warn    { background:#fef3e0; color:#c97d10 !important; border:1px solid rgba(201,125,16,.3); }
.banner-info    { background:#ddeef9; color:#1a6db8 !important; border:1px solid rgba(26,109,184,.3); }
.banner-error   { background:#fde9ed; color:#d02b4a !important; border:1px solid rgba(208,43,74,.3); }

.sec-hdr {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 10px; margin-bottom: 16px; border-bottom: 1.5px solid #d3e2ef;
}
.sec-hdr-icon {
    width: 34px; height: 34px; border-radius: 8px;
    background: linear-gradient(135deg,#0d8c7e,#1a6db8);
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; color: #fff !important;
}
.sec-hdr h3 { margin: 0; font-size: 1rem; color: #0b1d2e !important; }
.sec-hdr p  { margin: 0; font-size: .74rem; color: #6788a0 !important; }

[data-testid="stImage"] img { border-radius: 12px; border: 1px solid #d3e2ef; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid #d3e2ef; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: #b8ccdf; border-radius: 3px; }
</style>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&display=swap" rel="stylesheet"/>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  HELPER UTILITIES
# ═══════════════════════════════════════════════════════════

def banner(msg: str, kind: str = "info") -> None:
    icons = {"success": "✅", "warn": "⚠️", "info": "ℹ️", "error": "❌"}
    st.markdown(
        f'<div class="banner banner-{kind}">{icons.get(kind,"ℹ️")} {msg}</div>',
        unsafe_allow_html=True,
    )


def emp_initials(name: str) -> str:
    parts = name.strip().split()
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) > 1 else name[:2].upper()


def section_header(icon: str, title: str, sub: str = "") -> None:
    st.markdown(f"""
    <div class="sec-hdr">
        <div class="sec-hdr-icon">{icon}</div>
        <div>
            <h3>{title}</h3>
            {"<p>"+sub+"</p>" if sub else ""}
        </div>
    </div>
    """, unsafe_allow_html=True)


def get_employees() -> list:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM employees ORDER BY name").fetchall()
    return [dict(r) for r in rows]


def get_employee_by_id(emp_id: str):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,)).fetchone()
    return dict(row) if row else None


def employee_exists(emp_id: str) -> bool:
    return get_employee_by_id(emp_id) is not None


def today_attendance() -> list:
    today = date.today().isoformat()
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT a.*, e.name, e.department, e.designation, e.shift
               FROM attendance a JOIN employees e ON a.emp_id = e.emp_id
               WHERE a.date=? ORDER BY a.entry_time""", (today,)
        ).fetchall()
    return [dict(r) for r in rows]


def all_attendance() -> pd.DataFrame:
    with get_conn() as conn:
        df = pd.read_sql_query(
            """SELECT a.date, a.emp_id, e.name, e.department, e.designation,
                      e.shift, a.entry_time, a.status, a.confidence
               FROM attendance a JOIN employees e ON a.emp_id = e.emp_id
               ORDER BY a.date DESC, a.entry_time DESC""", conn)
    return df


def mark_attendance_db(emp_id: str, confidence: float) -> bool:
    today    = date.today().isoformat()
    now_time = datetime.now().strftime("%H:%M:%S")
    try:
        h, m, _ = [int(x) for x in now_time.split(":")]
        status = "Late" if (h * 60 + m) > (6 * 60 + 15) else "Present"
    except Exception:
        status = "Present"
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO attendance (emp_id, date, entry_time, status, confidence) VALUES (?,?,?,?,?)",
                (emp_id, today, now_time, status, round(confidence, 3)))
        return True
    except Exception:
        return False


def get_employee_photo(emp_id: str):
    """Return the first photo path for an employee, or None."""
    for f in sorted(os.listdir(DATASET_DIR)):
        if f.startswith(emp_id + "_") and f.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(DATASET_DIR, f)
    return None


# ═══════════════════════════════════════════════════════════
#  FACE RECOGNITION
# ═══════════════════════════════════════════════════════════

def recognize_face(frame_bgr):
    """
    Compare frame against all images in DATASET_DIR.
    Returns (emp_id, confidence%) or ("Unknown", 0.0).
    """
    if not DEEPFACE_AVAILABLE:
        return "Unknown", 0.0

    temp_path = os.path.join(BASE_DIR, "_temp_frame.jpg")
    cv2.imwrite(temp_path, frame_bgr)

    best_match    = "Unknown"
    best_distance = 1.0

    for fname in os.listdir(DATASET_DIR):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        emp_id = fname.rsplit("_", 1)[0]
        db_img = os.path.join(DATASET_DIR, fname)
        try:
            result = DeepFace.verify(
                img1_path=temp_path, img2_path=db_img,
                enforce_detection=False, model_name="VGG-Face",
                distance_metric="cosine")
            dist = result.get("distance", 1.0)
            if result.get("verified") and dist < best_distance:
                best_distance = dist
                best_match    = emp_id
        except Exception:
            continue

    try:
        os.remove(temp_path)
    except OSError:
        pass

    confidence = max(0.0, 1.0 - best_distance) * 100 if best_match != "Unknown" else 0.0
    return best_match, round(confidence, 1)


# ═══════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════

for k, v in {
    "page": "dashboard",
    "last_detection": None,
    "session_log": [],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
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
            <div style="font-size:.72rem;color:#6788a0;">Attendance Module</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    nav = {
        "dashboard":  ("📊", "Dashboard"),
        "register":   ("📸", "Register Employee"),
        "attendance": ("🎯", "Start Attendance"),
        "employees":  ("👥", "Employee Directory"),
        "log":        ("📋", "Attendance Log"),
    }
    for key, (icon, label) in nav.items():
        is_active = st.session_state.page == key
        if st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True,
                     type="primary" if is_active else "secondary"):
            st.session_state.page = key
            st.rerun()

    emps = get_employees()
    today_log = today_attendance()
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center;font-size:.78rem;color:#6788a0;">
        <b style="color:#0b1d2e;">{len(emps)}</b> registered &nbsp;·&nbsp;
        <b style="color:#0d8c7e;">{len(today_log)}</b> present today
    </div>
    """, unsafe_allow_html=True)

    if not DEEPFACE_AVAILABLE:
        st.markdown("---")
        st.warning("⚠️ `deepface` not installed. Face recognition disabled.\n\n`pip install deepface`")


# ═══════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════

if st.session_state.page == "dashboard":
    section_header("📊", "Dashboard Overview", "Today's attendance at a glance")

    emps      = get_employees()
    today_log = today_attendance()
    total     = len(emps)
    present   = sum(1 for r in today_log if r["status"] == "Present")
    late      = sum(1 for r in today_log if r["status"] == "Late")
    absent    = total - len(today_log)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Registered",    total)
    c2.metric("✅ Present Today", present, delta=f"+{present}" if present else None)
    c3.metric("⏰ Late Today",    late,    delta=f"⚠️ {late}" if late else "0")
    c4.metric("❌ Not Marked",    absent)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.last_detection:
        d = st.session_state.last_detection
        st.markdown("#### 🟢 Last Recognition")
        badge_cls = "badge-late" if d.get("status") == "Late" else "badge-present"

        photo_path = get_employee_photo(d["emp_id"])
        if photo_path and os.path.exists(photo_path):
            avatar_html = (
                f'<img src="data:image/jpeg;base64,{_img_to_b64(photo_path)}" '
                f'style="width:64px;height:64px;border-radius:50%;object-fit:cover;">'
            )
        else:
            avatar_html = f'<div class="emp-avatar">{emp_initials(d["name"])}</div>'

        st.markdown(f"""
        <div class="emp-card">
            {avatar_html}
            <div class="emp-info">
                <h3>{d['name']} &nbsp;
                    <span class="emp-badge {badge_cls}">{d.get('status','Present')}</span>
                </h3>
                <p>🆔 {d['emp_id']} &nbsp;·&nbsp; {d.get('dept','')} &nbsp;·&nbsp; {d.get('designation','')}</p>
                <p>🕐 Entry: <b>{d['time']}</b> &nbsp;·&nbsp; 🧠 Confidence: <b>{d['conf']}%</b></p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if today_log:
        st.markdown("#### 📋 Today's Attendance")
        df = pd.DataFrame(today_log)[["emp_id","name","department","shift","entry_time","status","confidence"]]
        df.columns = ["Emp ID","Name","Department","Shift","Entry Time","Status","Confidence"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        banner("No attendance marked today. Go to 'Start Attendance' to begin.", "info")


# ═══════════════════════════════════════════════════════════
#  PAGE: REGISTER EMPLOYEE
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "register":
    section_header("📸", "Register Employee", "Capture photos + save employee details to database")

    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.markdown("##### Employee Details")

        with st.form("reg_form", clear_on_submit=False):
            col1, col2 = st.columns(2)
            with col1:
                emp_id      = st.text_input("Employee ID *", placeholder="e.g. W-0042")
                name        = st.text_input("Full Name *", placeholder="e.g. Shashank Shekhar")
                department  = st.selectbox("Department",
                    ["Assembly","Quality Control","Welding","Packaging",
                     "Machining","Electrical","Logistics","Safety",
                     "Production","Maintenance","Management","Other"])
                shift = st.selectbox("Shift", [
                    "Morning (06:00–14:00)",
                    "Afternoon (14:00–22:00)",
                    "Night (22:00–06:00)"])
            with col2:
                designation = st.text_input("Designation", placeholder="e.g. Machine Operator")
                phone       = st.text_input("Phone Number", placeholder="+91 98765 43210")
                email       = st.text_input("Email", placeholder="worker@factory.com")
                notes       = st.text_area("Notes", placeholder="Any additional info…", height=80)

            st.markdown("---")
            st.markdown("##### 📷 Capture Method")
            capture_method = st.radio(
                "Choose how to provide photos:",
                ["📸 Use Webcam", "📁 Upload Photos"], horizontal=True)

            if capture_method == "📁 Upload Photos":
                uploaded_files = st.file_uploader(
                    "Upload employee photos (multiple allowed)",
                    type=["jpg","jpeg","png"], accept_multiple_files=True)
            else:
                uploaded_files = []

            submitted = st.form_submit_button(
                "💾 Save & Register Employee", use_container_width=True, type="primary")

        if submitted:
            if not emp_id.strip() or not name.strip():
                banner("Employee ID and Full Name are required.", "error")
            elif employee_exists(emp_id.strip()):
                banner(f"Employee ID '{emp_id}' already exists. Use a unique ID.", "warn")
            else:
                eid   = emp_id.strip()
                ename = name.strip()
                saved_count = 0

                if capture_method == "📁 Upload Photos" and uploaded_files:
                    for i, uf in enumerate(uploaded_files):
                        img = Image.open(uf)
                        path = os.path.join(DATASET_DIR, f"{eid}_{i}.jpg")
                        img.convert("RGB").save(path, "JPEG")
                        saved_count += 1

                if capture_method == "📸 Use Webcam":
                    st.session_state["_do_webcam_capture"] = True
                    st.session_state["_capture_eid"]   = eid
                    st.session_state["_capture_ename"] = ename

                try:
                    with get_conn() as conn:
                        conn.execute(
                            """INSERT INTO employees
                               (emp_id,name,department,designation,phone,email,shift,notes,reg_date,photo_dir)
                               VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (eid, ename, department, designation.strip(),
                             phone.strip(), email.strip(), shift, notes.strip(),
                             datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DATASET_DIR))
                    if capture_method == "📁 Upload Photos":
                        banner(f"✅ {ename} (ID: {eid}) registered with {saved_count} photos!", "success")
                    else:
                        banner(f"✅ {ename} (ID: {eid}) saved. Now capture photos below.", "success")
                except Exception as e:
                    banner(f"Database error: {e}", "error")

    # Webcam capture outside form
    if st.session_state.get("_do_webcam_capture"):
        eid   = st.session_state["_capture_eid"]
        ename = st.session_state["_capture_ename"]

        with right_col:
            st.markdown(f"##### 📷 Capturing photos for **{ename}**")
            banner(f"Opening camera — capturing {CAPTURE_COUNT} images. Stay still and face the camera.", "info")

            cam = cv2.VideoCapture(0)
            if not cam.isOpened():
                banner("Could not open camera. Check device connection.", "error")
            else:
                preview_placeholder = st.empty()
                prog = st.progress(0, text="Starting camera…")

                captured = 0
                attempts = 0

                while captured < CAPTURE_COUNT and attempts < 60:
                    ret, frame = cam.read()
                    if not ret:
                        attempts += 1
                        continue

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_placeholder.image(
                        rgb, use_container_width=True,
                        caption=f"Captured: {captured}/{CAPTURE_COUNT}")

                    if attempts % 10 == 0:
                        path = os.path.join(DATASET_DIR, f"{eid}_{captured}.jpg")
                        cv2.imwrite(path, frame)
                        captured += 1
                        prog.progress(
                            captured / CAPTURE_COUNT,
                            text=f"Photo {captured}/{CAPTURE_COUNT} saved…")

                    attempts += 1

                cam.release()

                if captured >= CAPTURE_COUNT:
                    prog.progress(1.0, text="✅ All photos captured!")
                    banner(f"✅ {captured} photos saved for {ename}!", "success")
                else:
                    banner(f"Only {captured}/{CAPTURE_COUNT} photos captured. Try again.", "warn")

            st.session_state["_do_webcam_capture"] = False

    # Show existing employees panel
    with right_col:
        if not st.session_state.get("_do_webcam_capture"):
            st.markdown("##### 👥 Registered Employees")
            emps = get_employees()
            if emps:
                for e in emps[:5]:
                    photo_path = get_employee_photo(e["emp_id"])
                    if photo_path and os.path.exists(photo_path):
                        avatar_html = (
                            f'<img src="data:image/jpeg;base64,{_img_to_b64(photo_path)}" '
                            f'style="width:48px;height:48px;border-radius:50%;object-fit:cover;flex-shrink:0;">'
                        )
                    else:
                        avatar_html = (
                            f'<div style="width:48px;height:48px;border-radius:50%;'
                            f'background:linear-gradient(135deg,#0d8c7e,#1a6db8);'
                            f'display:flex;align-items:center;justify-content:center;'
                            f'color:#fff;font-weight:700;font-size:.9rem;flex-shrink:0;">'
                            f'{emp_initials(e["name"])}</div>'
                        )
                    st.markdown(f"""
                    <div style="background:#fff;border:1px solid #d3e2ef;border-radius:12px;
                                padding:12px 16px;margin-bottom:8px;display:flex;align-items:center;
                                gap:12px;box-shadow:0 1px 6px rgba(11,29,46,.05);">
                        {avatar_html}
                        <div style="flex:1;">
                            <div style="font-weight:600;font-size:.9rem;color:#0b1d2e;">{e['name']}</div>
                            <div style="font-size:.75rem;color:#6788a0;">{e['emp_id']} &nbsp;·&nbsp; {e['department']}</div>
                        </div>
                        <span class="emp-badge badge-present">Registered</span>
                    </div>
                    """, unsafe_allow_html=True)
                if len(emps) > 5:
                    st.caption(f"… and {len(emps)-5} more")
            else:
                banner("No employees registered yet.", "info")


# ═══════════════════════════════════════════════════════════
#  PAGE: START ATTENDANCE
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "attendance":
    section_header("🎯", "Live Attendance Recognition", "AI face recognition marks attendance in real time")

    emps = get_employees()
    if not emps:
        banner("No employees registered. Please register employees first.", "warn")
        if st.button("Go to Register"):
            st.session_state.page = "register"
            st.rerun()
        st.stop()

    if not DEEPFACE_AVAILABLE:
        banner("DeepFace is not installed. Install it with: pip install deepface", "error")
        st.code("pip install deepface", language="bash")
        st.stop()

    st.markdown("""
    <div class="banner banner-info">
        🧠 <b>How it works:</b> Camera reads frames → DeepFace compares against registered photos →
        Match found → Attendance marked → Employee profile shown instantly.
    </div>
    """, unsafe_allow_html=True)

    ctrl1, ctrl2 = st.columns([1, 3])
    with ctrl1:
        run_camera = st.toggle("▶ Run Camera", value=False, key="cam_toggle_att")
    with ctrl2:
        recog_every = st.selectbox("Recognise every N frames", [10, 20, 30, 60], index=1)

    cam_col, info_col = st.columns([1.4, 1], gap="large")

    if run_camera:
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            banner("Cannot open camera. Check that no other app is using it.", "error")
            st.stop()

        frame_placeholder         = cam_col.empty()
        status_placeholder        = cam_col.empty()
        employee_card_placeholder = info_col.empty()
        session_placeholder       = info_col.empty()

        frame_counter = 0
        last_name     = "Scanning…"

        stop_button = st.button("⏹ Stop Camera", key="stop_cam")

        while not stop_button:
            ret, frame = cam.read()
            if not ret:
                break

            frame_counter += 1
            display_frame = frame.copy()

            if frame_counter % recog_every == 0:
                emp_id, confidence = recognize_face(frame)

                if emp_id != "Unknown":
                    emp = get_employee_by_id(emp_id)
                    if emp:
                        mark_attendance_db(emp_id, confidence)

                        today_str = date.today().isoformat()
                        with get_conn() as conn:
                            att_row = conn.execute(
                                "SELECT * FROM attendance WHERE emp_id=? AND date=?",
                                (emp_id, today_str)).fetchone()
                        att_status = dict(att_row)["status"] if att_row else "Present"

                        detection = {
                            "emp_id":      emp_id,
                            "name":        emp["name"],
                            "dept":        emp["department"],
                            "designation": emp["designation"],
                            "shift":       emp["shift"],
                            "time":        datetime.now().strftime("%H:%M:%S"),
                            "conf":        confidence,
                            "status":      att_status,
                        }
                        st.session_state.last_detection = detection

                        if not any(s["emp_id"] == emp_id for s in st.session_state.session_log):
                            st.session_state.session_log.append(detection)

                        last_name = emp["name"]

                        badge_cls  = "badge-late" if att_status == "Late" else "badge-present"
                        photo_path = get_employee_photo(emp_id)
                        if photo_path and os.path.exists(photo_path):
                            avatar_html = (
                                f'<img src="data:image/jpeg;base64,{_img_to_b64(photo_path)}" '
                                f'style="width:64px;height:64px;border-radius:50%;object-fit:cover;">'
                            )
                        else:
                            avatar_html = f'<div class="emp-avatar">{emp_initials(emp["name"])}</div>'

                        employee_card_placeholder.markdown(f"""
                        <div class="emp-card">
                            {avatar_html}
                            <div class="emp-info">
                                <h3>{emp['name']} &nbsp;
                                    <span class="emp-badge {badge_cls}">{att_status}</span>
                                </h3>
                                <p>🆔 <b>{emp['emp_id']}</b></p>
                                <p>🏭 {emp['department']} &nbsp;·&nbsp; {emp['designation'] or 'Worker'}</p>
                                <p>🌙 Shift: {emp['shift']}</p>
                                <p>📱 {emp['phone'] or '—'} &nbsp;·&nbsp; ✉️ {emp['email'] or '—'}</p>
                                <p>🧠 Confidence: <b>{confidence}%</b>
                                   &nbsp;·&nbsp; 🕐 <b>{datetime.now().strftime("%H:%M:%S")}</b></p>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    last_name = "Unknown"
                    employee_card_placeholder.markdown("""
                    <div class="emp-card">
                        <div class="emp-avatar" style="background:#d02b4a;">?</div>
                        <div class="emp-info">
                            <h3>Unknown Person &nbsp;
                                <span class="emp-badge badge-absent">Not Registered</span>
                            </h3>
                            <p>Face not found in database. Please register this employee.</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Frame overlay
            cv2.putText(display_frame, last_name,
                        (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 184, 164), 2, cv2.LINE_AA)
            cv2.putText(display_frame, datetime.now().strftime("%H:%M:%S"),
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1, cv2.LINE_AA)

            h_f, w_f = display_frame.shape[:2]
            blen, bthk, bcol = 30, 3, (15, 184, 164)
            for (x, y, dx, dy) in [(0,0,1,1),(w_f,0,-1,1),(0,h_f,1,-1),(w_f,h_f,-1,-1)]:
                cv2.line(display_frame, (x,y), (x+dx*blen,y), bcol, bthk)
                cv2.line(display_frame, (x,y), (x,y+dy*blen), bcol, bthk)

            cv2.circle(display_frame, (w_f-20, 20), 7, (0,0,255), -1)
            cv2.putText(display_frame, "REC", (w_f-60, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, use_container_width=True)

            status_placeholder.markdown(f"""
            <div style="text-align:center;font-size:.78rem;color:#6788a0;padding:6px 0;">
                🎯 LIVE &nbsp;·&nbsp; Frame {frame_counter} &nbsp;·&nbsp;
                Recognition every {recog_every} frames &nbsp;·&nbsp;
                {datetime.now().strftime("%H:%M:%S")}
            </div>
            """, unsafe_allow_html=True)

            if st.session_state.session_log:
                rows_html = ""
                for s in st.session_state.session_log[-6:][::-1]:
                    badge_cls = "badge-late" if s["status"] == "Late" else "badge-present"
                    rows_html += f"""
                    <div style="display:flex;align-items:center;gap:10px;padding:6px 0;
                                border-bottom:1px solid #eef4fa;">
                        <div style="width:32px;height:32px;border-radius:50%;
                                    background:linear-gradient(135deg,#0d8c7e,#1a6db8);
                                    display:flex;align-items:center;justify-content:center;
                                    color:#fff;font-size:.7rem;font-weight:700;flex-shrink:0;">
                            {emp_initials(s['name'])}
                        </div>
                        <div style="flex:1;">
                            <div style="font-size:.82rem;font-weight:600;color:#0b1d2e;">{s['name']}</div>
                            <div style="font-size:.7rem;color:#6788a0;">{s['dept']} · {s['time']}</div>
                        </div>
                        <span class="emp-badge {badge_cls}">{s['status']}</span>
                    </div>"""

                session_placeholder.markdown(f"""
                <div style="background:#fff;border:1px solid #d3e2ef;border-radius:14px;
                            padding:14px;margin-top:12px;">
                    <div style="font-weight:700;font-size:.85rem;margin-bottom:8px;color:#0b1d2e;">
                        📋 This Session
                    </div>
                    {rows_html}
                </div>
                """, unsafe_allow_html=True)

        cam.release()

    else:
        with cam_col:
            st.markdown("""
            <div style="background:#fff;border:1px solid #d3e2ef;border-radius:16px;
                        padding:60px 20px;text-align:center;">
                <div style="font-size:3rem;margin-bottom:10px;opacity:.3;">📷</div>
                <div style="font-weight:700;color:#6788a0;letter-spacing:.1em;
                            text-transform:uppercase;font-size:.85rem;">Camera Offline</div>
                <div style="font-size:.78rem;color:#9ab4c8;margin-top:4px;">
                    Toggle the switch above to start
                </div>
            </div>
            """, unsafe_allow_html=True)

        with info_col:
            today_log     = today_attendance()
            dataset_count = len([
                f for f in os.listdir(DATASET_DIR)
                if f.lower().endswith(('.jpg','.png','.jpeg'))
            ])
            st.markdown(f"""
            <div style="background:#fff;border:1px solid #d3e2ef;border-radius:14px;padding:18px;">
                <div style="font-weight:700;font-size:.9rem;margin-bottom:12px;color:#0b1d2e;">
                    📊 Quick Stats
                </div>
                <div style="display:flex;justify-content:space-between;padding:6px 0;
                            border-bottom:1px solid #eef4fa;font-size:.85rem;">
                    <span style="color:#6788a0;">Registered</span>
                    <b style="color:#0b1d2e;">{len(emps)}</b>
                </div>
                <div style="display:flex;justify-content:space-between;padding:6px 0;
                            border-bottom:1px solid #eef4fa;font-size:.85rem;">
                    <span style="color:#6788a0;">Present today</span>
                    <b style="color:#0d8c7e;">{len(today_log)}</b>
                </div>
                <div style="display:flex;justify-content:space-between;padding:6px 0;
                            border-bottom:1px solid #eef4fa;font-size:.85rem;">
                    <span style="color:#6788a0;">Dataset images</span>
                    <b style="color:#1a6db8;">{dataset_count}</b>
                </div>
                <div style="display:flex;justify-content:space-between;padding:6px 0;
                            font-size:.85rem;">
                    <span style="color:#6788a0;">Session detections</span>
                    <b style="color:#0b1d2e;">{len(st.session_state.session_log)}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  PAGE: EMPLOYEE DIRECTORY
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "employees":
    section_header("👥", "Employee Directory", "All registered employees and their details")

    emps = get_employees()
    if not emps:
        banner("No employees registered yet.", "info")
    else:
        search_col, dept_col, _ = st.columns([2, 1.5, 2])
        with search_col:
            search = st.text_input(
                "🔍 Search", placeholder="Name, ID, or department…",
                label_visibility="collapsed")
        with dept_col:
            depts = ["All"] + sorted({e["department"] for e in emps if e["department"]})
            dept_filter = st.selectbox("Department", depts, label_visibility="collapsed")

        filtered = [
            e for e in emps
            if (not search
                or search.lower() in e["name"].lower()
                or search.lower() in e["emp_id"].lower())
            and (dept_filter == "All" or e["department"] == dept_filter)
        ]

        today_ids = {r["emp_id"] for r in today_attendance()}

        st.caption(f"Showing {len(filtered)} of {len(emps)} employees")
        st.markdown("")

        for e in filtered:
            is_present = e["emp_id"] in today_ids
            badge_cls  = "badge-present" if is_present else "badge-absent"
            badge_text = "Present Today" if is_present else "Not Marked"

            photos = [
                f for f in os.listdir(DATASET_DIR)
                if f.startswith(e["emp_id"] + "_")
            ]
            photo_path = get_employee_photo(e["emp_id"])

            if photo_path and os.path.exists(photo_path):
                avatar_html = (
                    f'<img src="data:image/jpeg;base64,{_img_to_b64(photo_path)}" '
                    f'style="width:64px;height:64px;border-radius:50%;object-fit:cover;">'
                )
            else:
                avatar_html = f'<div class="emp-avatar">{emp_initials(e["name"])}</div>'

            st.markdown(f"""
            <div class="emp-card">
                {avatar_html}
                <div class="emp-info" style="flex:1;">
                    <h3>
                        {e['name']} &nbsp;
                        <span class="emp-badge {badge_cls}">{badge_text}</span>
                    </h3>
                    <p>🆔 <b>{e['emp_id']}</b> &nbsp;·&nbsp;
                       🏭 {e['department'] or '—'} &nbsp;·&nbsp;
                       💼 {e['designation'] or '—'}
                    </p>
                    <p>🌙 {e['shift'] or '—'} &nbsp;·&nbsp;
                       📱 {e['phone'] or '—'} &nbsp;·&nbsp;
                       ✉️ {e['email'] or '—'}
                    </p>
                    <p style="font-size:.74rem;color:#9ab4c8;">
                        📅 Registered: {e['reg_date'] or '—'} &nbsp;·&nbsp;
                        📷 {len(photos)} reference photos
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        with st.expander("⚠️ Delete Employee (Danger Zone)"):
            del_id = st.selectbox(
                "Select employee",
                [f"{e['emp_id']} — {e['name']}" for e in emps])
            if st.button("🗑️ Delete Selected Employee", type="primary"):
                eid_to_del = del_id.split(" — ")[0]
                removed = 0
                for f in os.listdir(DATASET_DIR):
                    if f.startswith(eid_to_del + "_"):
                        os.remove(os.path.join(DATASET_DIR, f))
                        removed += 1
                with get_conn() as conn:
                    conn.execute("DELETE FROM employees  WHERE emp_id=?", (eid_to_del,))
                    conn.execute("DELETE FROM attendance WHERE emp_id=?", (eid_to_del,))
                banner(f"Employee {eid_to_del} deleted with {removed} photos.", "warn")
                st.rerun()


# ═══════════════════════════════════════════════════════════
#  PAGE: ATTENDANCE LOG
# ═══════════════════════════════════════════════════════════

elif st.session_state.page == "log":
    section_header("📋", "Attendance Log", "Full historical attendance records")

    df = all_attendance()
    if df.empty:
        banner("No attendance records found.", "info")
    else:
        col1, col2, col3, col4 = st.columns([1.2, 1.2, 1, 1])
        with col1:
            date_filter = st.date_input("Filter by date", value=None, key="log_date")
        with col2:
            name_search = st.text_input(
                "Search name", placeholder="Name or ID…",
                label_visibility="collapsed")
        with col3:
            status_f = st.selectbox("Status", ["All","Present","Late"],
                                    label_visibility="collapsed")
        with col4:
            dept_opts = ["All"] + sorted(df["department"].dropna().unique().tolist())
            dept_f = st.selectbox("Department", dept_opts, label_visibility="collapsed")

        filtered_df = df.copy()
        if date_filter:
            filtered_df = filtered_df[filtered_df["date"] == str(date_filter)]
        if name_search:
            mask = (
                filtered_df["name"].str.contains(name_search, case=False, na=False) |
                filtered_df["emp_id"].str.contains(name_search, case=False, na=False)
            )
            filtered_df = filtered_df[mask]
        if status_f != "All":
            filtered_df = filtered_df[filtered_df["status"] == status_f]
        if dept_f != "All":
            filtered_df = filtered_df[filtered_df["department"] == dept_f]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records",    len(filtered_df))
        m2.metric("Unique Employees", filtered_df["emp_id"].nunique())
        m3.metric("Present",          len(filtered_df[filtered_df["status"]=="Present"]))
        m4.metric("Late",             len(filtered_df[filtered_df["status"]=="Late"]))

        st.markdown("")
        disp = filtered_df.rename(columns={
            "date":        "Date",
            "emp_id":      "Emp ID",
            "name":        "Name",
            "department":  "Department",
            "designation": "Designation",
            "shift":       "Shift",
            "entry_time":  "Entry Time",
            "status":      "Status",
            "confidence":  "Confidence",
        })
        st.dataframe(disp, use_container_width=True, hide_index=True)

        st.markdown("")
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            data=csv_bytes,
            file_name=f"attendance_export_{date.today()}.csv",
            mime="text/csv",
            type="primary",
        )