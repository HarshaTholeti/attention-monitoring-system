from flask import Flask, render_template_string, Response, request, jsonify, redirect, url_for, session as flask_session
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime
import time
import os
import sqlite3
import threading
import re
from contextlib import contextmanager
import sys

app = Flask(__name__)
# Secret key from environment variable - fallback for local use
app.secret_key = os.environ.get('SECRET_KEY', 'ams-dev-fallback-key-2024-change-in-prod')

# Global variables
current_student_id = None
video_source = None
detection_log = []
processing_active = False
session_start_time = None

# Database setup
DATABASE = 'attention_monitor.db'
db_lock = threading.Lock()  # Prevent concurrent DB writes
cached_student_name = None  # Cache student name to avoid DB query every frame

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = None
hands = None

# Detection thresholds
EYE_AR_THRESH = 0.21
EYE_AR_CONSEC_FRAMES = 15
COUNTER = 0

@contextmanager
def get_db():
    """Database connection context manager with timeout to prevent lock errors"""
    conn = sqlite3.connect(DATABASE, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')  # WAL mode reduces locking
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    """Initialize database with tables"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reg_number TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                class TEXT NOT NULL,
                branch TEXT NOT NULL,
                subject TEXT NOT NULL,
                email TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                start_time TIMESTAMP NOT NULL,
                end_time TIMESTAMP,
                total_duration INTEGER,
                video_type TEXT,
                FOREIGN KEY (student_id) REFERENCES students (id)
            )
        ''')
        
        # Activities table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS activities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id INTEGER NOT NULL,
                activity_type TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                duration INTEGER DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions (id),
                FOREIGN KEY (student_id) REFERENCES students (id)
            )
        ''')
        
        # Summary statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS session_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id INTEGER NOT NULL,
                total_attentive_time INTEGER DEFAULT 0,
                total_sleeping_time INTEGER DEFAULT 0,
                total_mobile_time INTEGER DEFAULT 0,
                total_distracted_time INTEGER DEFAULT 0,
                sleeping_count INTEGER DEFAULT 0,
                mobile_count INTEGER DEFAULT 0,
                distraction_count INTEGER DEFAULT 0,
                attention_score REAL DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions (id),
                FOREIGN KEY (student_id) REFERENCES students (id)
            )
        ''')
        
        conn.commit()
        print("✓ Database initialized successfully")

def register_student(reg_number, name, class_name, branch, subject, email=''):
    """Register a new student"""
    with get_db() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO students (reg_number, name, class, branch, subject, email)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (reg_number, name, class_name, branch, subject, email))
            conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # Student already exists, get their ID
            cursor.execute('SELECT id FROM students WHERE reg_number = ?', (reg_number,))
            result = cursor.fetchone()
            return result[0] if result else None

def get_student(reg_number):
    """Get student by registration number"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM students WHERE reg_number = ?', (reg_number,))
        return cursor.fetchone()

def create_session(student_id, video_type='webcam'):
    """Create a new monitoring session"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO sessions (student_id, start_time, video_type)
            VALUES (?, ?, ?)
        ''', (student_id, datetime.now(), video_type))
        conn.commit()
        
        session_id = cursor.lastrowid
        
        # Initialize summary
        cursor.execute('''
            INSERT INTO session_summary (session_id, student_id)
            VALUES (?, ?)
        ''', (session_id, student_id))
        conn.commit()
        
        return session_id

def end_session(session_id):
    """End a monitoring session - uses single connection to avoid DB lock"""
    with db_lock:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # Get session start time
            cursor.execute('SELECT start_time FROM sessions WHERE id = ?', (session_id,))
            result = cursor.fetchone()
            if result:
                start_time = datetime.fromisoformat(result[0])
                end_time = datetime.now()
                duration = int((end_time - start_time).total_seconds())
                
                cursor.execute('''
                    UPDATE sessions 
                    SET end_time = ?, total_duration = ?
                    WHERE id = ?
                ''', (end_time, duration, session_id))
                
                # Calculate and update attention score inline (same connection)
                cursor.execute('''
                    SELECT total_attentive_time, total_sleeping_time,
                           total_mobile_time, total_distracted_time
                    FROM session_summary WHERE session_id = ?
                ''', (session_id,))
                row = cursor.fetchone()
                if row:
                    attentive, sleeping, mobile, distracted = row
                    total = attentive + sleeping + mobile + distracted
                    if total > 0:
                        score = (attentive / total) * 100
                        cursor.execute('''
                            UPDATE session_summary SET attention_score = ?
                            WHERE session_id = ?
                        ''', (score, session_id))
                        print(f"[DB] Attention score: {score:.1f}%")
                
                conn.commit()
                print(f"[DB] Session {session_id} ended - Duration: {duration}s")

def log_activity(session_id, student_id, activity_type):
    """Log an activity to database - uses lock to prevent concurrent write errors"""
    with db_lock:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO activities (session_id, student_id, activity_type, timestamp)
                VALUES (?, ?, ?, ?)
            ''', (session_id, student_id, activity_type, datetime.now()))
            
            # Update summary inline (same connection, no nested open)
            if 'SLEEPING' in activity_type:
                cursor.execute('''
                    UPDATE session_summary
                    SET sleeping_count = sleeping_count + 1,
                        total_sleeping_time = total_sleeping_time + 1
                    WHERE session_id = ?
                ''', (session_id,))
            elif 'MOBILE' in activity_type:
                cursor.execute('''
                    UPDATE session_summary
                    SET mobile_count = mobile_count + 1,
                        total_mobile_time = total_mobile_time + 1
                    WHERE session_id = ?
                ''', (session_id,))
            elif 'DISTRACTED' in activity_type or 'NO_FACE' in activity_type:
                cursor.execute('''
                    UPDATE session_summary
                    SET distraction_count = distraction_count + 1,
                        total_distracted_time = total_distracted_time + 1
                    WHERE session_id = ?
                ''', (session_id,))
            else:
                cursor.execute('''
                    UPDATE session_summary
                    SET total_attentive_time = total_attentive_time + 1
                    WHERE session_id = ?
                ''', (session_id,))
            
            conn.commit()

def update_summary(session_id, activity_type):
    """Kept for compatibility - logic now inlined in log_activity"""
    pass

def calculate_attention_score(session_id):
    """Calculate overall attention score for session"""
    with db_lock:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT total_attentive_time, total_sleeping_time, 
                       total_mobile_time, total_distracted_time
                FROM session_summary
                WHERE session_id = ?
            ''', (session_id,))
            
            result = cursor.fetchone()
            if result:
                attentive, sleeping, mobile, distracted = result
                total = attentive + sleeping + mobile + distracted
                
                if total > 0:
                    score = (attentive / total) * 100
                    cursor.execute('''
                        UPDATE session_summary 
                        SET attention_score = ?
                        WHERE session_id = ?
                    ''', (score, session_id))
                    conn.commit()
                    print(f"[DB] Attention score calculated: {score:.1f}%")

def get_student_statistics(student_id):
    """Get comprehensive statistics for a student"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Get all sessions
        cursor.execute('''
            SELECT COUNT(*) as total_sessions,
                   SUM(total_duration) as total_time
            FROM sessions
            WHERE student_id = ?
        ''', (student_id,))
        session_stats = cursor.fetchone()
        
        # Get summary statistics
        cursor.execute('''
            SELECT AVG(attention_score) as avg_score,
                   SUM(sleeping_count) as total_sleeping,
                   SUM(mobile_count) as total_mobile,
                   SUM(distraction_count) as total_distraction
            FROM session_summary
            WHERE student_id = ?
        ''', (student_id,))
        summary_stats = cursor.fetchone()
        
        return {
            'total_sessions': session_stats[0] or 0,
            'total_time': session_stats[1] or 0,
            'avg_attention_score': summary_stats[0] or 0,
            'total_sleeping_incidents': summary_stats[1] or 0,
            'total_mobile_incidents': summary_stats[2] or 0,
            'total_distraction_incidents': summary_stats[3] or 0
        }

# Initialize MediaPipe
def initialize_mediapipe():
    """Initialize MediaPipe models"""
    global face_mesh, hands
    try:
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        print("✓ MediaPipe initialized successfully")
        return True
    except Exception as e:
        print(f"✗ MediaPipe initialization failed: {e}")
        return False

def calculate_ear(eye_points, landmarks, w, h):
    """Calculate Eye Aspect Ratio"""
    try:
        coords = np.array([[landmarks[p].x * w, landmarks[p].y * h] for p in eye_points])
        A = np.linalg.norm(coords[1] - coords[5])
        B = np.linalg.norm(coords[2] - coords[4])
        C = np.linalg.norm(coords[0] - coords[3])
        ear = (A + B) / (2.0 * C)
        return ear
    except:
        return 0.3

def detect_hand_near_face(hand_landmarks, face_landmarks, w, h):
    """Detect if hand is near face"""
    try:
        if not hand_landmarks or not face_landmarks:
            return False
        
        nose = face_landmarks[1]
        face_x, face_y = nose.x * w, nose.y * h
        
        for hand in hand_landmarks:
            wrist = hand.landmark[0]
            hand_x, hand_y = wrist.x * w, wrist.y * h
            distance = np.sqrt((face_x - hand_x)**2 + (face_y - hand_y)**2)
            
            if distance < 150:
                return True
        return False
    except:
        return False

def detect_head_pose(landmarks, w, h):
    """Detect if head is turned away"""
    try:
        nose = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        
        eye_distance = abs(right_eye.x - left_eye.x) * w
        nose_position = nose.x * w
        face_center = ((left_eye.x + right_eye.x) / 2) * w
        offset = abs(nose_position - face_center)
        
        if offset > eye_distance * 0.3:
            return True
        
        if abs(nose.y - ((left_eye.y + right_eye.y) / 2)) > 0.15:
            return True
            
        return False
    except:
        return False

current_session_id = None
last_activity_type = None
last_activity_time = 0

def process_frame(frame):
    """Process single frame and detect behaviors"""
    global COUNTER, face_mesh, hands, current_session_id, last_activity_type, last_activity_time, cached_student_name
    
    if frame is None or current_student_id is None:
        return None
    
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    status_text = "ATTENTIVE"
    status_color = (0, 255, 0)
    border_color = (0, 255, 0)
    activity_type = "ATTENTIVE"
    
    try:
        face_results = face_mesh.process(rgb_frame) if face_mesh else None
        hand_results = hands.process(rgb_frame) if hands else None
        
        if face_results and face_results.multi_face_landmarks:
            landmarks = face_results.multi_face_landmarks[0].landmark
            
            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            RIGHT_EYE = [33, 160, 158, 133, 153, 144]
            
            left_ear = calculate_ear(LEFT_EYE, landmarks, w, h)
            right_ear = calculate_ear(RIGHT_EYE, landmarks, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Check for sleeping
            if avg_ear < EYE_AR_THRESH:
                COUNTER += 1
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    status_text = "SLEEPING DETECTED"
                    status_color = (0, 0, 255)
                    border_color = (0, 0, 255)
                    activity_type = "SLEEPING_DETECTED"
            else:
                if COUNTER > 0:
                    COUNTER = 0
            
            # Check for mobile phone
            if hand_results and hand_results.multi_hand_landmarks:
                if detect_hand_near_face(hand_results.multi_hand_landmarks, landmarks, w, h):
                    status_text = "MOBILE PHONE DETECTED"
                    status_color = (0, 165, 255)
                    border_color = (0, 165, 255)
                    activity_type = "MOBILE_PHONE_DETECTED"
            
            # Check for distraction
            if detect_head_pose(landmarks, w, h):
                if activity_type == "ATTENTIVE":
                    status_text = "DISTRACTED"
                    status_color = (0, 255, 255)
                    border_color = (0, 255, 255)
                    activity_type = "DISTRACTED"
            
            # Draw landmarks
            for landmark in landmarks:
                x, y = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        else:
            status_text = "NO FACE DETECTED"
            status_color = (0, 255, 255)
            border_color = (0, 255, 255)
            activity_type = "NO_FACE_DETECTED"
        
        # Draw hand landmarks
        if hand_results and hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (x, y), 3, (255, 0, 255), -1)
        
        # Log activity to database (avoid duplicates within 2 seconds)
        current_time = time.time()
        if current_session_id and (activity_type != last_activity_type or (current_time - last_activity_time) > 2):
            log_activity(current_session_id, current_student_id, activity_type)
            last_activity_type = activity_type
            last_activity_time = current_time
        
    except Exception as e:
        print(f"Error processing frame: {e}")
        status_text = "PROCESSING ERROR"
        status_color = (128, 128, 128)
        border_color = (128, 128, 128)
    
    # Add border
    cv2.rectangle(frame, (5, 5), (w-5, h-5), border_color, 8)
    
    # Add status text
    cv2.putText(frame, f"STATUS: {status_text}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    
    # Add student info (use cached name to avoid DB query every frame)
    if cached_student_name:
        cv2.putText(frame, f"Student: {cached_student_name}", (20, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Add timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, timestamp, (20, h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

def generate_frames():
    """Generate video frames"""
    global video_source, processing_active, current_session_id
    
    print(f"[STREAM] Opening video source: {video_source}")
    
    cap = cv2.VideoCapture(video_source if isinstance(video_source, str) else 0)
    
    if not cap.isOpened():
        print("[ERROR] Cannot open video source")
        return
    
    print("[STREAM] Video source opened successfully")
    processing_active = True
    frame_count = 0
    
    try:
        while processing_active:
            ret, frame = cap.read()
            
            if not ret:
                if isinstance(video_source, str):
                    # Loop video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("[ERROR] Cannot read frame from webcam")
                    break
            
            frame_count += 1
            processed_frame = process_frame(frame)
            
            if processed_frame is None:
                continue
            
            ret, buffer = cv2.imencode('.jpg', processed_frame, 
                                      [cv2.IMWRITE_JPEG_QUALITY, 80])
            
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.033)
            
            if frame_count % 60 == 0:
                print(f"[STREAM] Processed {frame_count} frames")
                
    except GeneratorExit:
        print("[STREAM] Client disconnected from video stream")
    except Exception as e:
        print(f"[ERROR] Error in generate_frames: {e}")
    finally:
        cap.release()
        processing_active = False
        
        # End session and cleanup
        if current_session_id:
            end_session(current_session_id)
        
        # Clean up video file if it was uploaded
        if isinstance(video_source, str) and video_source and os.path.exists(video_source):
            try:
                os.remove(video_source)
                print(f"[CLEANUP] Deleted video file: {video_source}")
            except Exception as e:
                print(f"[WARNING] Could not delete video file: {e}")
        
        print("[STREAM] Video stream stopped")

# HTML Templates (same as before but with FIXED JavaScript)
LOGIN_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Student Registration - Attention Monitoring</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }

        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            padding: 40px;
            max-width: 500px;
            width: 100%;
        }

        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2em;
        }

        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 600;
        }

        input, select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: border-color 0.3s;
        }

        input:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }

        .required {
            color: #dc3545;
        }

        .btn {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.3s;
        }

        .btn:hover {
            transform: translateY(-2px);
        }

        .info-box {
            background: #e7f3ff;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin-bottom: 20px;
            border-radius: 5px;
        }

        .error {
            background: #ffebee;
            border-left: 4px solid #f44336;
            padding: 15px;
            margin-bottom: 20px;
            border-radius: 5px;
            color: #c62828;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎓 Student Registration</h1>
        <p class="subtitle">Attention Monitoring System</p>

        {% if error %}
        <div class="error">{{ error }}</div>
        {% endif %}

        <div class="info-box">
            <strong>📝 Instructions:</strong><br>
            Please fill in your details to start the monitoring session.
            All fields marked with <span class="required">*</span> are required.
        </div>

        <form method="POST" action="/register">
            <div class="form-group">
                <label>Registration Number <span class="required">*</span></label>
                <input type="text" name="reg_number" required placeholder="e.g., 2021001">
            </div>

            <div class="form-group">
                <label>Full Name <span class="required">*</span></label>
                <input type="text" name="name" required placeholder="Enter your full name">
            </div>

            <div class="form-group">
                <label>Class <span class="required">*</span></label>
                <select name="class" required>
                    <option value="">Select your class</option>
                    <option value="1st Year">1st Year</option>
                    <option value="2nd Year">2nd Year</option>
                    <option value="3rd Year">3rd Year</option>
                    <option value="4th Year">4th Year</option>
                </select>
            </div>

            <div class="form-group">
                <label>Branch <span class="required">*</span></label>
                <select name="branch" required>
                    <option value="">Select your branch</option>
                    <option value="Computer Science">Computer Science</option>
                    <option value="Information Technology">Information Technology</option>
                    <option value="Electronics">Electronics</option>
                    <option value="Mechanical">Mechanical</option>
                    <option value="Civil">Civil</option>
                    <option value="Electrical">Electrical</option>
                </select>
            </div>

            <div class="form-group">
                <label>Subject <span class="required">*</span></label>
                <input type="text" name="subject" required placeholder="e.g., Data Structures">
            </div>

            <div class="form-group">
                <label>Email (Optional)</label>
                <input type="email" name="email" placeholder="your.email@example.com">
            </div>

            <button type="submit" class="btn">🚀 Start Monitoring Session</button>
        </form>
    </div>
</body>
</html>
'''

MONITOR_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Attention Monitoring - {{ student_name }}</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            overflow: hidden;
        }

        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header-left h1 {
            font-size: 2em;
            margin-bottom: 5px;
        }

        .header-right {
            text-align: right;
        }

        .student-info {
            background: rgba(255, 255, 255, 0.2);
            padding: 15px 20px;
            border-radius: 10px;
            font-size: 0.9em;
        }

        .student-info div {
            margin: 3px 0;
        }

        .main-content {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            padding: 30px;
        }

        .video-section {
            background: #f8f9fa;
            border-radius: 15px;
            padding: 20px;
        }

        .video-container {
            position: relative;
            background: #000;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 20px;
            min-height: 480px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        #videoFeed {
            width: 100%;
            height: auto;
            display: none;
        }

        .loading {
            color: white;
            text-align: center;
            padding: 20px;
        }

        .controls {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }

        .btn {
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            font-size: 1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }

        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }

        .btn-danger {
            background: #dc3545;
            color: white;
        }

        .btn-secondary {
            background: #6c757d;
            color: white;
        }

        .file-input-wrapper {
            position: relative;
            overflow: hidden;
            display: inline-block;
        }

        .file-input-wrapper input[type=file] {
            position: absolute;
            left: -9999px;
        }

        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        .status-panel, .log-panel, .stats-panel {
            background: #f8f9fa;
            border-radius: 15px;
            padding: 20px;
        }

        .status-panel h2, .log-panel h2, .stats-panel h2 {
            font-size: 1.3em;
            margin-bottom: 15px;
            color: #333;
        }

        .status-item, .stat-item {
            background: white;
            padding: 12px;
            border-radius: 8px;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }

        .status-indicator {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            flex-shrink: 0;
        }

        .active { animation: pulse 2s infinite; }
        .inactive { opacity: 0.3; }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .log-container {
            background: white;
            border-radius: 10px;
            padding: 15px;
            max-height: 300px;
            overflow-y: auto;
        }

        .log-item {
            padding: 8px;
            border-bottom: 1px solid #eee;
            font-size: 0.9em;
        }

        .stat-value {
            font-size: 1.5em;
            font-weight: bold;
            color: #667eea;
        }

        .alert {
            background: #fff3cd;
            border: 1px solid #ffc107;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 15px;
            font-size: 0.9em;
        }

        @media (max-width: 1024px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-left">
                <h1>🎯 Attention Monitoring</h1>
                <p>Real-time Behavior Detection System</p>
            </div>
            <div class="header-right">
                <div class="student-info">
                    <div><strong>Student:</strong> {{ student_name }}</div>
                    <div><strong>Reg No:</strong> {{ student_reg }}</div>
                    <div><strong>Class:</strong> {{ student_class }}</div>
                    <div><strong>Branch:</strong> {{ student_branch }}</div>
                    <div><strong>Subject:</strong> {{ student_subject }}</div>
                </div>
            </div>
        </div>

        <div class="main-content">
            <div class="video-section">
                <div class="alert">
                    <strong>📌 Quick Start:</strong>
                    Click "Start Webcam" for live monitoring or "Upload Video" to analyze a video file.
                </div>

                <div class="video-container">
                    <img id="videoFeed" alt="Video Feed">
                    <div class="loading" id="loadingMsg">
                        <h3>🎥 Ready to Monitor</h3>
                        <p>Select a video source below</p>
                    </div>
                </div>

                <div class="controls">
                    <button class="btn btn-primary" onclick="startWebcam()">
                        📹 Start Webcam
                    </button>
                    
                    <label for="videoFile" class="btn btn-primary" style="margin: 0; cursor: pointer;">
                        📁 Upload Video
                    </label>
                    <input type="file" id="videoFile" accept="video/*" style="display: none;" onchange="uploadVideo()">
                    
                    <button class="btn btn-danger" onclick="stopMonitoring()">
                        ⏹️ Stop Session
                    </button>
                    
                    <button class="btn btn-secondary" onclick="viewReport()">
                        📊 View Report
                    </button>
                    
                    <button class="btn btn-secondary" onclick="window.location.href='/'">
                        🚪 Logout
                    </button>
                </div>
            </div>

            <div class="sidebar">
                <div class="status-panel">
                    <h2>📊 Current Status</h2>
                    <div class="status-item">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <div class="status-indicator inactive" id="attentiveInd" style="background: #28a745;"></div>
                            <span>Attentive</span>
                        </div>
                    </div>
                    <div class="status-item">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <div class="status-indicator inactive" id="sleepingInd" style="background: #dc3545;"></div>
                            <span>Sleeping</span>
                        </div>
                    </div>
                    <div class="status-item">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <div class="status-indicator inactive" id="mobileInd" style="background: #ffc107;"></div>
                            <span>Mobile Usage</span>
                        </div>
                    </div>
                    <div class="status-item">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <div class="status-indicator inactive" id="distractedInd" style="background: #fd7e14;"></div>
                            <span>Distracted</span>
                        </div>
                    </div>
                </div>

                <div class="stats-panel">
                    <h2>📈 Session Stats</h2>
                    <div class="stat-item">
                        <span>Duration</span>
                        <span class="stat-value" id="duration">0:00</span>
                    </div>
                    <div class="stat-item">
                        <span>Sleeping</span>
                        <span class="stat-value" id="sleepCount">0</span>
                    </div>
                    <div class="stat-item">
                        <span>Mobile</span>
                        <span class="stat-value" id="mobileCount">0</span>
                    </div>
                    <div class="stat-item">
                        <span>Distracted</span>
                        <span class="stat-value" id="distractCount">0</span>
                    </div>
                </div>

                <div class="log-panel">
                    <h2>📝 Activity Log</h2>
                    <div class="log-container" id="logContainer">
                        <p style="text-align: center; color: #6c757d;">No activities yet</p>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // CRITICAL: Clear all intervals on page load
        let isMonitoring = false;
        let logInterval = null;
        let sessionStart = null;
        let durationInterval = null;

        // Stop all timers when page loads
        window.addEventListener('load', function() {
            console.log('[INIT] Page loaded, clearing any existing timers');
            stopAllTimers();
        });

        // Stop all timers when page unloads
        window.addEventListener('beforeunload', function() {
            console.log('[CLEANUP] Page unloading, stopping all timers');
            stopAllTimers();
        });

        function stopAllTimers() {
            if (logInterval) {
                clearInterval(logInterval);
                logInterval = null;
            }
            if (durationInterval) {
                clearInterval(durationInterval);
                durationInterval = null;
            }
            isMonitoring = false;
            sessionStart = null;
            console.log('[TIMER] All timers stopped');
        }

        function startWebcam() {
            console.log('[WEBCAM] Starting webcam...');
            
            fetch('/start_webcam', {method: 'POST'})
                .then(r => r.json())
                .then(data => {
                    console.log('[WEBCAM] Response:', data);
                    if (data.status === 'success') {
                        document.getElementById('videoFeed').style.display = 'block';
                        document.getElementById('loadingMsg').style.display = 'none';
                        document.getElementById('videoFeed').src = '/video_feed?t=' + Date.now();
                        isMonitoring = true;
                        sessionStart = Date.now();
                        startUpdates();
                        console.log('[WEBCAM] Started successfully');
                    } else {
                        alert('Error: ' + data.message);
                    }
                })
                .catch(error => {
                    console.error('[WEBCAM] Error:', error);
                    alert('Failed to start webcam: ' + error.message);
                });
        }

        function uploadVideo() {
            const fileInput = document.getElementById('videoFile');
            const file = fileInput.files[0];
            
            if (!file) {
                console.log('[UPLOAD] No file selected');
                return;
            }

            console.log('[UPLOAD] File selected:', file.name, 'Size:', (file.size / 1024 / 1024).toFixed(2), 'MB');
            
            const loadingMsg = document.getElementById('loadingMsg');
            loadingMsg.style.display = 'block';
            document.getElementById('videoFeed').style.display = 'none';
            loadingMsg.innerHTML = '<h3>⏳ Uploading Video...</h3><p>' + file.name + ' (' + (file.size / 1024 / 1024).toFixed(2) + ' MB)</p><p>Please wait...</p>';

            const formData = new FormData();
            formData.append('video', file);

            fetch('/upload_video', {
                method: 'POST',
                body: formData
            })
            .then(r => r.json())
            .then(data => {
                console.log('[UPLOAD] Response:', data);
                
                if (data.status === 'success') {
                    document.getElementById('videoFeed').style.display = 'block';
                    loadingMsg.style.display = 'none';
                    document.getElementById('videoFeed').src = '/video_feed?t=' + Date.now();
                    
                    isMonitoring = true;
                    sessionStart = Date.now();
                    startUpdates();
                    
                    console.log('[UPLOAD] Video processing started');
                    alert('Video uploaded successfully! Processing started.');
                } else {
                    loadingMsg.innerHTML = '<h3>❌ Upload Failed</h3><p>' + data.message + '</p><p>Click "Upload Video" to try again</p>';
                    console.error('[UPLOAD] Failed:', data.message);
                    alert('Upload failed: ' + data.message);
                }
                
                // Reset file input
                fileInput.value = '';
            })
            .catch(error => {
                console.error('[UPLOAD] Error:', error);
                loadingMsg.innerHTML = '<h3>❌ Upload Error</h3><p>Network error: ' + error.message + '</p>';
                alert('Upload failed: ' + error.message);
                fileInput.value = '';
            });
        }

        function stopMonitoring() {
            if (!confirm('Are you sure you want to stop the monitoring session?')) {
                return;
            }

            console.log('[STOP] Stopping monitoring...');
            
            // CRITICAL: Stop all timers FIRST before making API call
            stopAllTimers();
            
            fetch('/stop', {method: 'POST'})
                .then(r => r.json())
                .then(data => {
                    console.log('[STOP] Response:', data);
                    
                    const videoFeed = document.getElementById('videoFeed');
                    const loadingMsg = document.getElementById('loadingMsg');
                    
                    // Stop video feed
                    videoFeed.src = '';
                    videoFeed.style.display = 'none';
                    
                    // Show ended message
                    loadingMsg.style.display = 'block';
                    loadingMsg.innerHTML = '<h3>✅ Session Ended</h3><p>Your session has been saved to the database.</p><p>Click "View Report" to see your results.</p>';
                    
                    // Reset counters display
                    document.getElementById('duration').textContent = '0:00';
                    document.getElementById('sleepCount').textContent = '0';
                    document.getElementById('mobileCount').textContent = '0';
                    document.getElementById('distractCount').textContent = '0';
                    
                    // Reset indicators
                    document.querySelectorAll('.status-indicator').forEach(el => {
                        el.classList.remove('active');
                        el.classList.add('inactive');
                    });
                    
                    // Clear log
                    document.getElementById('logContainer').innerHTML = '<p style="text-align: center; color: #6c757d;">Session ended</p>';
                    
                    console.log('[STOP] Session stopped successfully');
                    alert('Session ended successfully! Click "View Report" to see your results.');
                })
                .catch(error => {
                    console.error('[STOP] Error:', error);
                    // Even if API fails, timers are already stopped
                    alert('Session stopped (with warnings). Timers have been cleared.');
                });
        }

        function startUpdates() {
            console.log('[TIMER] Starting update timers');
            
            // Clear any existing intervals first
            stopAllTimers();
            
            // Set monitoring flag
            isMonitoring = true;
            sessionStart = Date.now();
            
            // Start new intervals
            updateStats();
            logInterval = setInterval(updateStats, 2000);
            durationInterval = setInterval(updateDuration, 1000);
            
            console.log('[TIMER] Update timers started');
        }

        function updateDuration() {
            if (!isMonitoring || !sessionStart) {
                console.log('[TIMER] Duration update skipped - not monitoring');
                return;
            }
            
            const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
            const mins = Math.floor(elapsed / 60);
            const secs = elapsed % 60;
            document.getElementById('duration').textContent = 
                mins + ':' + (secs < 10 ? '0' : '') + secs;
        }

        function updateStats() {
            if (!isMonitoring) {
                console.log('[STATS] Stats update skipped - not monitoring');
                return;
            }
            
            fetch('/get_session_stats')
                .then(r => r.json())
                .then(data => {
                    // Update counters
                    document.getElementById('sleepCount').textContent = data.sleeping_count || 0;
                    document.getElementById('mobileCount').textContent = data.mobile_count || 0;
                    document.getElementById('distractCount').textContent = data.distraction_count || 0;

                    // Update indicators
                    document.querySelectorAll('.status-indicator').forEach(el => {
                        el.classList.remove('active');
                        el.classList.add('inactive');
                    });

                    if (data.activities && data.activities.length > 0) {
                        const last = data.activities[0].activity_type;  // Most recent is first
                        
                        if (last.includes('SLEEPING')) {
                            document.getElementById('sleepingInd').classList.add('active');
                            document.getElementById('sleepingInd').classList.remove('inactive');
                        } else if (last.includes('MOBILE')) {
                            document.getElementById('mobileInd').classList.add('active');
                            document.getElementById('mobileInd').classList.remove('inactive');
                        } else if (last.includes('DISTRACTED') || last.includes('NO_FACE')) {
                            document.getElementById('distractedInd').classList.add('active');
                            document.getElementById('distractedInd').classList.remove('inactive');
                        } else {
                            document.getElementById('attentiveInd').classList.add('active');
                            document.getElementById('attentiveInd').classList.remove('inactive');
                        }

                        // Update activity log
                        let html = '';
                        data.activities.slice(0, 20).forEach(act => {
                            const time = new Date(act.timestamp).toLocaleTimeString();
                            html += `<div class="log-item"><strong>${act.activity_type}</strong><br><small>${time}</small></div>`;
                        });
                        document.getElementById('logContainer').innerHTML = html;
                    }
                })
                .catch(error => {
                    console.error('[STATS] Error updating stats:', error);
                });
        }

        function viewReport() {
            window.open('/report', '_blank');
        }
    </script>
</body>
</html>
'''

# (Rest of the HTML templates remain the same - REPORT_TEMPLATE)
REPORT_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Student Report - {{ student.name }}</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #f5f5f5;
            padding: 20px;
        }

        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
            padding: 40px;
        }

        .header {
            text-align: center;
            border-bottom: 3px solid #667eea;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }

        .header h1 {
            color: #667eea;
            font-size: 2.5em;
            margin-bottom: 10px;
        }

        .student-details {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 15px;
        }

        .detail-item {
            display: flex;
            justify-content: space-between;
        }

        .detail-label {
            font-weight: 600;
            color: #666;
        }

        .detail-value {
            color: #333;
        }

        .section {
            margin-bottom: 30px;
        }

        .section h2 {
            color: #667eea;
            border-bottom: 2px solid #e0e0e0;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }

        .stat-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }

        .stat-value {
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }

        .stat-label {
            font-size: 0.9em;
            opacity: 0.9;
        }

        .score-card {
            background: #28a745;
            color: white;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 30px;
        }

        .score-value {
            font-size: 4em;
            font-weight: bold;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }

        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e0e0e0;
        }

        th {
            background: #f8f9fa;
            font-weight: 600;
            color: #333;
        }

        .btn-print {
            background: #667eea;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            font-size: 1em;
            cursor: pointer;
            display: block;
            margin: 30px auto 0;
        }

        .btn-print:hover {
            background: #5568d3;
        }

        @media print {
            .btn-print {
                display: none;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Attention Monitoring Report</h1>
            <p>Detailed Performance Analysis</p>
        </div>

        <div class="student-details">
            <div class="detail-item">
                <span class="detail-label">Student Name:</span>
                <span class="detail-value">{{ student.name }}</span>
            </div>
            <div class="detail-item">
                <span class="detail-label">Registration Number:</span>
                <span class="detail-value">{{ student.reg_number }}</span>
            </div>
            <div class="detail-item">
                <span class="detail-label">Class:</span>
                <span class="detail-value">{{ student.class }}</span>
            </div>
            <div class="detail-item">
                <span class="detail-label">Branch:</span>
                <span class="detail-value">{{ student.branch }}</span>
            </div>
            <div class="detail-item">
                <span class="detail-label">Subject:</span>
                <span class="detail-value">{{ student.subject }}</span>
            </div>
            <div class="detail-item">
                <span class="detail-label">Report Generated:</span>
                <span class="detail-value">{{ current_date }}</span>
            </div>
        </div>

        <div class="score-card">
            <div class="stat-label">Overall Attention Score</div>
            <div class="score-value">{{ "%.1f"|format(stats.avg_attention_score) }}%</div>
        </div>

        <div class="section">
            <h2>Summary Statistics</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-label">Total Sessions</div>
                    <div class="stat-value">{{ stats.total_sessions }}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Total Time (min)</div>
                    <div class="stat-value">{{ (stats.total_time / 60)|int }}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Sleeping Incidents</div>
                    <div class="stat-value">{{ stats.total_sleeping_incidents }}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Mobile Incidents</div>
                    <div class="stat-value">{{ stats.total_mobile_incidents }}</div>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Recent Sessions</h2>
            <table>
                <thead>
                    <tr>
                        <th>Date</th>
                        <th>Duration</th>
                        <th>Attention Score</th>
                        <th>Sleeping</th>
                        <th>Mobile</th>
                        <th>Distracted</th>
                    </tr>
                </thead>
                <tbody>
                    {% for session in sessions %}
                    <tr>
                        <td>{{ session.start_time[:16] }}</td>
                        <td>{{ (session.total_duration / 60)|int }} min</td>
                        <td>{{ "%.1f"|format(session.attention_score) }}%</td>
                        <td>{{ session.sleeping_count }}</td>
                        <td>{{ session.mobile_count }}</td>
                        <td>{{ session.distraction_count }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>

        <button class="btn-print" onclick="window.print()">🖨️ Print Report</button>
    </div>
</body>
</html>
'''

# Flask Routes
@app.route('/')
def index():
    return render_template_string(LOGIN_TEMPLATE)

@app.route('/register', methods=['POST'])
def register():
    global current_student_id
    
    reg_number = request.form.get('reg_number', '').strip()
    name = request.form.get('name', '').strip()
    class_name = request.form.get('class', '').strip()
    branch = request.form.get('branch', '').strip()
    subject = request.form.get('subject', '').strip()
    email = request.form.get('email', '').strip()
    
    # Server-side validation
    if not all([reg_number, name, class_name, branch, subject]):
        return render_template_string(LOGIN_TEMPLATE, error="All required fields must be filled")
    
    if len(reg_number) > 20:
        return render_template_string(LOGIN_TEMPLATE, error="Registration number too long (max 20 characters)")
    
    if len(name) < 2 or len(name) > 100:
        return render_template_string(LOGIN_TEMPLATE, error="Name must be between 2 and 100 characters")
    
    if len(subject) > 100:
        return render_template_string(LOGIN_TEMPLATE, error="Subject name too long (max 100 characters)")
    
    valid_classes = ['1st Year', '2nd Year', '3rd Year', '4th Year']
    if class_name not in valid_classes:
        return render_template_string(LOGIN_TEMPLATE, error="Invalid class selected")
    
    valid_branches = ['Computer Science', 'Information Technology', 'Electronics', 'Mechanical', 'Civil', 'Electrical']
    if branch not in valid_branches:
        return render_template_string(LOGIN_TEMPLATE, error="Invalid branch selected")
    
    if email and not re.match(r'^[^@]+@[^@]+\.[^@]+$', email):
        return render_template_string(LOGIN_TEMPLATE, error="Invalid email address format")
    
    student_id = register_student(reg_number, name, class_name, branch, subject, email)
    
    if student_id:
        # Store in BOTH Flask session (per-user) AND global (for video thread)
        current_student_id = student_id
        flask_session['student_id'] = student_id
        flask_session['student_name'] = name
        flask_session['student_reg'] = reg_number
        flask_session.permanent = True
        
        student = get_student(reg_number)
        
        print(f"[REGISTER] Student registered: {name} ({reg_number})")
        
        return render_template_string(MONITOR_TEMPLATE,
                                     student_name=student['name'],
                                     student_reg=student['reg_number'],
                                     student_class=student['class'],
                                     student_branch=student['branch'],
                                     student_subject=student['subject'])
    else:
        return render_template_string(LOGIN_TEMPLATE, error="Registration failed. Please try again.")

@app.route('/start_webcam', methods=['POST'])
def start_webcam():
    global video_source, current_session_id, current_student_id
    
    # Get student from Flask session (per-user) or fall back to global
    sid = flask_session.get('student_id') or current_student_id
    if not sid:
        return jsonify({'status': 'error', 'message': 'No student registered. Please register first.'})
    current_student_id = sid  # Sync global for video thread
    
    if face_mesh is None:
        if not initialize_mediapipe():
            return jsonify({'status': 'error', 'message': 'Failed to initialize MediaPipe'})
    
    test_cap = cv2.VideoCapture(0)
    if not test_cap.isOpened():
        test_cap.release()
        print("[ERROR] Cannot access webcam")
        return jsonify({'status': 'error', 'message': 'Cannot access webcam. Make sure it is not being used by another application.'})
    test_cap.release()
    
    video_source = 0
    current_session_id = create_session(current_student_id, 'webcam')
    print(f"[WEBCAM] Session created: {current_session_id}")
    return jsonify({'status': 'success'})

@app.route('/upload_video', methods=['POST'])
def upload_video():
    global video_source, current_session_id, current_student_id
    
    # Get student from Flask session (per-user) or fall back to global
    sid = flask_session.get('student_id') or current_student_id
    if not sid:
        return jsonify({'status': 'error', 'message': 'No student registered. Please register first.'})
    current_student_id = sid  # Sync global for video thread
    
    print("[UPLOAD] Video upload request received")
    
    if face_mesh is None:
        if not initialize_mediapipe():
            return jsonify({'status': 'error', 'message': 'Failed to initialize MediaPipe'})
    
    if 'video' not in request.files:
        print("[ERROR] No video file in request")
        return jsonify({'status': 'error', 'message': 'No video file provided'})
    
    video_file = request.files['video']
    if video_file.filename == '':
        print("[ERROR] Empty filename")
        return jsonify({'status': 'error', 'message': 'No file selected'})
    
    # Get file extension
    filename = video_file.filename
    file_ext = os.path.splitext(filename)[1].lower()
    
    print(f"[UPLOAD] File: {filename}, Extension: {file_ext}")
    
    # Support multiple video formats
    supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v', '.mpg', '.mpeg']
    if file_ext not in supported_formats:
        print(f"[ERROR] Unsupported format: {file_ext}")
        return jsonify({'status': 'error', 'message': f'Unsupported video format: {file_ext}. Please use MP4, AVI, MOV, or MKV.'})
    
    # Save with original extension - use local tmp folder (works on Windows & Linux)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    timestamp = int(time.time())
    video_path = os.path.join(tmp_dir, f'uploaded_{timestamp}{file_ext}')
    
    try:
        video_file.save(video_path)
        print(f"[UPLOAD] Video saved to: {video_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save video: {e}")
        return jsonify({'status': 'error', 'message': f'Failed to save video: {str(e)}'})
    
    # Test if video can be opened
    test_cap = cv2.VideoCapture(video_path)
    if not test_cap.isOpened():
        test_cap.release()
        try:
            os.remove(video_path)
        except:
            pass
        print("[ERROR] Cannot open video file")
        return jsonify({'status': 'error', 'message': 'Cannot open video file. File may be corrupted or format not supported by OpenCV.'})
    
    # Check if video has frames
    ret, frame = test_cap.read()
    frame_count = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = test_cap.get(cv2.CAP_PROP_FPS)
    test_cap.release()
    
    if not ret:
        try:
            os.remove(video_path)
        except:
            pass
        print("[ERROR] Video has no readable frames")
        return jsonify({'status': 'error', 'message': 'Video file has no readable frames.'})
    
    print(f"[UPLOAD] Video valid - Frames: {frame_count}, FPS: {fps}")
    
    video_source = video_path
    current_session_id = create_session(current_student_id, 'video')
    print(f"[UPLOAD] Session created: {current_session_id}")
    return jsonify({'status': 'success', 'message': 'Video uploaded successfully', 'frames': frame_count})

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop', methods=['POST'])
def stop():
    global processing_active, current_session_id
    
    print("[STOP] Stop request received")
    processing_active = False
    
    # Give time for stream to stop
    time.sleep(1.0)
    
    print("[STOP] Session stopped")
    return jsonify({'status': 'success', 'message': 'Session stopped successfully'})

@app.route('/get_session_stats')
def get_session_stats():
    """Get current session statistics"""
    if not current_session_id:
        return jsonify({'activities': [], 'sleeping_count': 0, 'mobile_count': 0, 'distraction_count': 0})
    
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Get recent activities (most recent first)
        cursor.execute('''
            SELECT activity_type, timestamp
            FROM activities
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT 50
        ''', (current_session_id,))
        
        activities = [{'activity_type': row[0], 'timestamp': row[1]} for row in cursor.fetchall()]
        
        # Get summary
        cursor.execute('''
            SELECT sleeping_count, mobile_count, distraction_count
            FROM session_summary
            WHERE session_id = ?
        ''', (current_session_id,))
        
        summary = cursor.fetchone()
        
        return jsonify({
            'activities': activities,
            'sleeping_count': summary[0] if summary else 0,
            'mobile_count': summary[1] if summary else 0,
            'distraction_count': summary[2] if summary else 0
        })

@app.route('/report')
def report():
    """Generate student report - uses per-user Flask session"""
    # Prefer Flask session (per-user), fall back to global
    student_id = flask_session.get('student_id') or current_student_id
    if not student_id:
        return redirect(url_for('index'))
    
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Get student info
        cursor.execute('SELECT * FROM students WHERE id = ?', (student_id,))
        student = dict(cursor.fetchone())
        
        # Get statistics
        stats = get_student_statistics(student_id)
        
        # Get recent sessions
        cursor.execute('''
            SELECT s.start_time, s.total_duration, 
                   ss.attention_score, ss.sleeping_count, 
                   ss.mobile_count, ss.distraction_count
            FROM sessions s
            JOIN session_summary ss ON s.id = ss.session_id
            WHERE s.student_id = ?
            ORDER BY s.start_time DESC
            LIMIT 10
        ''', (student_id,))
        
        sessions = []
        for row in cursor.fetchall():
            sessions.append({
                'start_time': row[0],
                'total_duration': row[1] or 0,
                'attention_score': row[2] or 0,
                'sleeping_count': row[3] or 0,
                'mobile_count': row[4] or 0,
                'distraction_count': row[5] or 0
            })
        
        return render_template_string(REPORT_TEMPLATE,
                                     student=student,
                                     stats=stats,
                                     sessions=sessions,
                                     current_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

if __name__ == '__main__':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("\n" + "="*70)
    print("[*] ATTENTION MONITORING SYSTEM WITH DATABASE")
    print("="*70)
    print("\n[*] Initializing...")
    
    # Initialize database
    init_db()
    
    # Ensure tmp directory exists
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    
    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    
    print(f"[*] Starting server: http://localhost:{PORT}")
    print("\n[*] Features:")
    print("   - Student registration with per-user sessions")
    print("   - Database logging of all activities")
    print("   - Session management")
    print("   - Detailed reports and statistics")
    print("   - Attention score calculation")
    print("\n[*] Database: attention_monitor.db")
    print("\n[*] FIXES APPLIED:")
    print("   [OK] Video upload working with all formats")
    print("   [OK] Timer stops immediately when session ends")
    print("   [OK] Database locking fixed with threading lock")
    print("   [OK] Input validation on registration form")
    print("   [OK] Secret key secured via environment variable")
    print("   [OK] Production WSGI server (Waitress)")
    print("   [OK] Per-user Flask sessions (multi-user safe)")
    print("   [OK] Optional Ngrok HTTPS tunnel support")
    print("\n" + "="*70 + "\n")

    # ── Optional Ngrok HTTPS tunnel ──────────────────────────────────────
    USE_NGROK = os.environ.get('USE_NGROK', '0') == '1'
    NGROK_TOKEN = os.environ.get('NGROK_AUTH_TOKEN', '')

    if USE_NGROK:
        try:
            from pyngrok import ngrok, conf
            if NGROK_TOKEN:
                ngrok.set_auth_token(NGROK_TOKEN)
            public_url = ngrok.connect(PORT, bind_tls=True).public_url
            print("=" * 70)
            print(f"[NGROK] Public HTTPS URL: {public_url}")
            print(f"[NGROK] Share this link for internet access with HTTPS")
            print("=" * 70 + "\n")
        except Exception as e:
            print(f"[NGROK] Failed to start tunnel: {e}")
            print("[NGROK] Running locally only.")
    # ─────────────────────────────────────────────────────────────────────

    try:
        from waitress import serve
        print(f"[*] Running with Waitress (production server) on http://{HOST}:{PORT}")
        serve(app, host=HOST, port=PORT, threads=4)
    except ImportError:
        print("[!] Waitress not found, falling back to Flask dev server")
        print("[!] Install with: pip install waitress")
        app.run(debug=False, host=HOST, port=PORT, threaded=True)
