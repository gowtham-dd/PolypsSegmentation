# Polyp Detection System

A web application for real-time polyp detection and segmentation using YOLOv8. Designed for medical professionals to assist in colonoscopy procedures.

## Features

- **Patient Management**: Add and view patient records
- **Image/Video Diagnosis**: Upload medical images or videos for polyp detection
- **Real-time Detection**: Live camera feed with instant polyp segmentation
- **Results Tracking**: Store and view diagnosis history for each patient

## Quick Start

1. **Install dependencies:**
```bash
pip install flask ultralytics opencv-python numpy pillow
```

2. **Run the application:**
```bash
python app.py
```

3. **Open your browser to:**
```
http://localhost:5000
```

## Usage

1. **Dashboard**: View all patients and their diagnosis history
2. **Diagnose**: Upload images/videos for polyp detection
3. **Live Feed**: Real-time camera detection with segmentation overlays
4. **Patient Details**: View complete diagnosis history for each patient

## Model

- Uses YOLOv8 segmentation model
- Automatically loads from `artifacts/model_training/best.pt`
- Falls back to default YOLO model if custom model not available

## File Support

- **Images**: JPG, PNG, JPEG
- **Videos**: MP4, AVI, MOV
- **Max Size**: 50MB per file

The application provides a complete system for medical professionals to detect and track polyps in patient examinations.