import os
import cv2
import numpy as np
import base64
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename
import sqlite3

app = Flask(__name__)
app.config['SECRET_KEY'] = 'polyp-diagnosis-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
app.config['DATABASE'] = 'patients.db'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Initialize database and directories
def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            image_path TEXT,
            video_path TEXT,
            result_data TEXT,
            confidence REAL,
            polyp_count INTEGER,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Insert sample patients if none exist
    cursor.execute("SELECT COUNT(*) FROM patients")
    if cursor.fetchone()[0] == 0:
        sample_patients = [
            ('P001', 'John Smith', 45, 'Male'),
            ('P002', 'Emma Wilson', 38, 'Female'),
            ('P003', 'Robert Brown', 62, 'Male'),
            ('P004', 'Sarah Johnson', 29, 'Female')
        ]
        cursor.executemany(
            'INSERT INTO patients (patient_id, name, age, gender) VALUES (?, ?, ?, ?)',
            sample_patients
        )
    
    conn.commit()
    conn.close()

def get_db_connection():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn

# Initialize database and create directories
init_db()
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Load YOLO model
try:
    model_path = 'artifacts/model_training/best.pt'
    if os.path.exists(model_path):
        model = YOLO(model_path)
        print("✅ YOLO model loaded successfully")
    else:
        print("⚠️  Model file not found, using default YOLO model")
        model = YOLO('yolov8n-seg.pt')
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

class PolypDetector:
    def __init__(self, model, confidence=0.25):
        self.model = model
        self.confidence = confidence

    def process_image(self, image_path):
        """Process single image and return results"""
        try:
            # Run inference
            results = self.model(image_path, conf=self.confidence)
            
            if len(results) == 0:
                return None, 0.0, 0
            
            result = results[0]
            boxes = result.boxes
            
            if boxes is None or len(boxes) == 0:
                return None, 0.0, 0
            
            # Get confidence and count
            confidence = float(boxes.conf[0]) if len(boxes.conf) > 0 else 0.0
            polyp_count = len(boxes)
            
            # Create visualization
            annotated_frame = result.plot()
            
            # Convert to base64 for web display
            _, buffer = cv2.imencode('.jpg', annotated_frame)
            result_image = base64.b64encode(buffer).decode('utf-8')
            
            return result_image, confidence, polyp_count
            
        except Exception as e:
            print(f"Error processing image: {e}")
            return None, 0.0, 0

    def process_frame(self, frame):
        """Process single frame for real-time detection"""
        try:
            # Run inference
            results = self.model(frame, conf=self.confidence, verbose=False)
            
            if len(results) == 0:
                return frame, 0.0, 0
            
            result = results[0]
            boxes = result.boxes
            
            if boxes is None:
                return frame, 0.0, 0
            
            # Create visualization
            annotated_frame = result.plot()
            
            # Get detection info
            confidence = float(boxes.conf[0]) if len(boxes.conf) > 0 else 0.0
            polyp_count = len(boxes)
            
            return annotated_frame, confidence, polyp_count
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame, 0.0, 0

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Global detector instance
detector = PolypDetector(model) if model else None

@app.route('/')
def dashboard():
    """Main dashboard showing patient list"""
    conn = get_db_connection()
    patients = conn.execute('''
        SELECT p.*, 
               COUNT(d.id) as diagnosis_count,
               MAX(d.created_at) as last_diagnosis
        FROM patients p
        LEFT JOIN diagnoses d ON p.patient_id = d.patient_id
        GROUP BY p.patient_id
        ORDER BY p.created_at DESC
    ''').fetchall()
    conn.close()
    return render_template('dashboard.html', patients=patients)

@app.route('/patient/<patient_id>')
def patient_detail(patient_id):
    """Patient detail page with diagnosis history"""
    conn = get_db_connection()
    patient = conn.execute(
        'SELECT * FROM patients WHERE patient_id = ?', (patient_id,)
    ).fetchone()
    diagnoses = conn.execute(
        'SELECT * FROM diagnoses WHERE patient_id = ? ORDER BY created_at DESC', (patient_id,)
    ).fetchall()
    conn.close()
    
    if patient is None:
        return "Patient not found", 404
        
    return render_template('patient_detail.html', patient=patient, diagnoses=diagnoses)

@app.route('/diagnose', methods=['GET', 'POST'])
def diagnose():
    """Diagnosis page for image/video upload"""
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file selected'})
        
        file = request.files['file']
        patient_id = request.form.get('patient_id', 'unknown')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            # Add timestamp to make filename unique
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            if not detector:
                return jsonify({'error': 'Model not available'})
            
            # Process the file
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Image processing
                result_image, confidence, polyp_count = detector.process_image(filepath)
                
                if result_image:
                    # Save diagnosis to database
                    conn = get_db_connection()
                    conn.execute(
                        '''INSERT INTO diagnoses (patient_id, image_path, confidence, polyp_count, status)
                           VALUES (?, ?, ?, ?, ?)''',
                        (patient_id, filename, confidence, polyp_count, 'completed')
                    )
                    conn.commit()
                    conn.close()
                    
                    return jsonify({
                        'success': True,
                        'result_image': result_image,
                        'confidence': confidence,
                        'polyp_count': polyp_count,
                        'type': 'image'
                    })
                else:
                    return jsonify({'error': 'No polyps detected'})
            
            elif filename.lower().endswith(('.mp4', '.avi', '.mov')):
                # Video processing - extract first frame with detection
                cap = cv2.VideoCapture(filepath)
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    result_frame, confidence, polyp_count = detector.process_frame(frame)
                    
                    # Convert result frame to base64
                    _, buffer = cv2.imencode('.jpg', result_frame)
                    result_image = base64.b64encode(buffer).decode('utf-8')
                    
                    # Save diagnosis to database
                    conn = get_db_connection()
                    conn.execute(
                        '''INSERT INTO diagnoses (patient_id, video_path, confidence, polyp_count, status)
                           VALUES (?, ?, ?, ?, ?)''',
                        (patient_id, filename, confidence, polyp_count, 'completed')
                    )
                    conn.commit()
                    conn.close()
                    
                    return jsonify({
                        'success': True,
                        'result_image': result_image,
                        'confidence': confidence,
                        'polyp_count': polyp_count,
                        'type': 'video'
                    })
                else:
                    return jsonify({'error': 'Failed to read video file'})
        
        return jsonify({'error': 'Invalid file type'})
    
    # GET request - show diagnose page
    patient_id = request.args.get('patient_id', '')
    return render_template('diagnose.html', patient_id=patient_id)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/live_feed')
def live_feed():
    """Live camera feed page with real-time processing"""
    return render_template('live_feed.html')

@app.route('/add_patient', methods=['POST'])
def add_patient():
    """Add new patient to database"""
    data = request.get_json()
    patient_id = data.get('patient_id')
    name = data.get('name')
    age = data.get('age')
    gender = data.get('gender')
    
    if not patient_id or not name:
        return jsonify({'error': 'Patient ID and name are required'})
    
    conn = get_db_connection()
    try:
        conn.execute(
            'INSERT OR REPLACE INTO patients (patient_id, name, age, gender) VALUES (?, ?, ?, ?)',
            (patient_id, name, age, gender)
        )
        conn.commit()
        conn.close()
        return jsonify({'success': True, 'message': 'Patient added successfully'})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/process_frame', methods=['POST'])
def process_frame():
    """API endpoint for processing frames (for live feed)"""
    if not detector:
        return jsonify({'error': 'Model not available'})
    
    try:
        data = request.get_json()
        image_data = data.get('image_data')
        
        if not image_data:
            return jsonify({'error': 'No image data provided'})
        
        # Decode base64 image
        image_data = image_data.split(',')[1]  # Remove data:image/jpeg;base64, prefix
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode image'})
        
        # Process frame
        result_frame, confidence, polyp_count = detector.process_frame(frame)
        
        # Encode result back to base64
        _, buffer = cv2.imencode('.jpg', result_frame)
        result_image = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'result_image': f'data:image/jpeg;base64,{result_image}',
            'confidence': confidence,
            'polyp_count': polyp_count
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing error: {str(e)}'})

if __name__ == '__main__':
    print("🚀 Starting Polyp Diagnosis System...")
    print("📁 Upload folder:", app.config['UPLOAD_FOLDER'])
    print("📊 Database:", app.config['DATABASE'])
    print("🔬 Model available:", model is not None)
    print("🌐 Server starting on http://localhost:5000")
    
    # Use localhost instead of 0.0.0.0 for better browser compatibility
    app.run(debug=True, host='localhost', port=5000)