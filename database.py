import sqlite3
import os
from datetime import datetime
from config import Config

def get_db_connection():
    conn = sqlite3.connect(Config.DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    
    # Patients table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Diagnoses table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            image_path TEXT,
            video_path TEXT,
            result_data TEXT,
            confidence REAL,
            polyp_count INTEGER,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
        )
    ''')
    
    conn.commit()
    conn.close()

def add_patient(patient_id, name, age=None, gender=None):
    conn = get_db_connection()
    conn.execute(
        'INSERT OR REPLACE INTO patients (patient_id, name, age, gender) VALUES (?, ?, ?, ?)',
        (patient_id, name, age, gender)
    )
    conn.commit()
    conn.close()

def add_diagnosis(patient_id, image_path=None, video_path=None, result_data=None, confidence=0.0, polyp_count=0):
    conn = get_db_connection()
    conn.execute(
        '''INSERT INTO diagnoses (patient_id, image_path, video_path, result_data, confidence, polyp_count, status)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (patient_id, image_path, video_path, str(result_data), confidence, polyp_count, 'completed')
    )
    conn.commit()
    conn.close()

def get_all_patients():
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
    return patients

def get_patient_diagnoses(patient_id):
    conn = get_db_connection()
    diagnoses = conn.execute(
        'SELECT * FROM diagnoses WHERE patient_id = ? ORDER BY created_at DESC',
        (patient_id,)
    ).fetchall()
    conn.close()
    return diagnoses

def get_patient_by_id(patient_id):
    conn = get_db_connection()
    patient = conn.execute(
        'SELECT * FROM patients WHERE patient_id = ?',
        (patient_id,)
    ).fetchone()
    conn.close()
    return patient