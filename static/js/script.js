// Global variables
let socket = null;
let mediaStream = null;
let isProcessing = false;

// Initialize when document is ready
document.addEventListener('DOMContentLoaded', function() {
    initializeSocket();
    initializeEventListeners();
});

// Socket.IO initialization
function initializeSocket() {
    socket = io();
    
    socket.on('connect', function() {
        console.log('Connected to server');
        updateStatus('Connected to live feed');
    });
    
    socket.on('disconnect', function() {
        console.log('Disconnected from server');
        updateStatus('Disconnected');
    });
    
    socket.on('processed_frame', function(data) {
        displayProcessedFrame(data);
    });
    
    socket.on('error', function(data) {
        console.error('Socket error:', data);
        updateStatus('Error: ' + data.message);
    });
}

// Initialize event listeners
function initializeEventListeners() {
    // File upload handling
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const uploadForm = document.getElementById('uploadForm');
    
    if (uploadArea && fileInput) {
        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', handleDragOver);
        uploadArea.addEventListener('drop', handleFileDrop);
        
        fileInput.addEventListener('change', handleFileSelect);
        uploadForm.addEventListener('submit', handleFormSubmit);
    }
    
    // Live feed controls
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    
    if (startBtn) {
        startBtn.addEventListener('click', startCamera);
    }
    if (stopBtn) {
        stopBtn.addEventListener('click', stopCamera);
    }
}

// File upload handling
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = 'copy';
    document.getElementById('uploadArea').style.backgroundColor = '#f0f8ff';
}

function handleFileDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    document.getElementById('uploadArea').style.backgroundColor = '';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
}

function handleFile(file) {
    const fileName = document.getElementById('fileName');
    const fileInfo = document.getElementById('fileInfo');
    const processBtn = document.querySelector('.btn-process');
    
    fileName.textContent = file.name;
    fileInfo.style.display = 'flex';
    processBtn.disabled = false;
    
    // Store file for form submission
    document.getElementById('fileInput').files = file;
}

function removeFile() {
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('fileInfo');
    const processBtn = document.querySelector('.btn-process');
    
    fileInput.value = '';
    fileInfo.style.display = 'none';
    processBtn.disabled = true;
}

async function handleFormSubmit(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const loadingOverlay = document.getElementById('loadingOverlay');
    
    loadingOverlay.style.display = 'flex';
    
    try {
        const response = await fetch('/diagnose', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayDiagnosisResults(result);
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while processing the file');
    } finally {
        loadingOverlay.style.display = 'none';
    }
}

function displayDiagnosisResults(result) {
    const resultsContent = document.getElementById('resultsContent');
    
    resultsContent.innerHTML = `
        <div class="diagnosis-success">
            <div class="success-header">
                <i class="fas fa-check-circle"></i>
                <h3>Diagnosis Complete</h3>
            </div>
            <div class="diagnosis-stats">
                <div class="stat">
                    <label>Confidence:</label>
                    <span class="confidence-value">${(result.confidence * 100).toFixed(1)}%</span>
                </div>
                <div class="stat">
                    <label>Polyps Detected:</label>
                    <span class="polyp-count">${result.polyp_count}</span>
                </div>
                <div class="stat">
                    <label>File Type:</label>
                    <span class="file-type">${result.type}</span>
                </div>
            </div>
            <div class="result-image">
                <img src="data:image/jpeg;base64,${result.result_image}" alt="Diagnosis Result">
            </div>
        </div>
    `;
}

// Live feed functions
async function startCamera() {
    try {
        const cameraSelect = document.getElementById('cameraSelect');
        const deviceId = cameraSelect.value;
        
        const constraints = {
            video: {
                deviceId: deviceId ? { exact: deviceId } : undefined,
                width: { ideal: 640 },
                height: { ideal: 480 }
            }
        };
        
        mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
        const videoElement = document.getElementById('videoElement');
        videoElement.srcObject = mediaStream;
        
        document.getElementById('startBtn').style.display = 'none';
        document.getElementById('stopBtn').style.display = 'inline-block';
        
        updateStatus('Camera started - Processing frames');
        startFrameProcessing();
        populateCameraList();
        
    } catch (error) {
        console.error('Error starting camera:', error);
        updateStatus('Error starting camera: ' + error.message);
    }
}

function stopCamera() {
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    const videoElement = document.getElementById('videoElement');
    videoElement.srcObject = null;
    
    document.getElementById('startBtn').style.display = 'inline-block';
    document.getElementById('stopBtn').style.display = 'none';
    
    updateStatus('Camera stopped');
    isProcessing = false;
}

async function populateCameraList() {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(device => device.kind === 'videoinput');
        const cameraSelect = document.getElementById('cameraSelect');
        
        // Clear existing options except the first one
        while (cameraSelect.options.length > 1) {
            cameraSelect.remove(1);
        }
        
        videoDevices.forEach(device => {
            const option = document.createElement('option');
            option.value = device.deviceId;
            option.text = device.label || `Camera ${cameraSelect.options.length}`;
            cameraSelect.appendChild(option);
        });
        
    } catch (error) {
        console.error('Error enumerating cameras:', error);
    }
}

function startFrameProcessing() {
    isProcessing = true;
    processVideoFrame();
}

async function processVideoFrame() {
    if (!isProcessing || !mediaStream) return;
    
    const videoElement = document.getElementById('videoElement');
    const canvasElement = document.getElementById('canvasElement');
    const context = canvasElement.getContext('2d');
    
    // Set canvas dimensions to match video
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;
    
    // Draw current video frame to canvas
    context.drawImage(videoElement, 0, 0, canvasElement.width, canvasElement.height);
    
    // Convert canvas to base64
    const imageData = canvasElement.toDataURL('image/jpeg', 0.8);
    
    // Send to server for processing
    if (socket && socket.connected) {
        socket.emit('video_frame', imageData);
    }
    
    // Continue processing
    setTimeout(() => processVideoFrame(), 100); // 10 FPS
}

function displayProcessedFrame(data) {
    const processedImage = document.getElementById('processedImage');
    const confidenceValue = document.getElementById('confidenceValue');
    const polypCount = document.getElementById('polypCount');
    
    processedImage.src = data.image;
    processedImage.style.display = 'block';
    confidenceValue.textContent = (data.confidence * 100).toFixed(1) + '%';
    polypCount.textContent = data.polyp_count;
}

// Patient management
function showAddPatientModal() {
    document.getElementById('addPatientModal').style.display = 'block';
}

function closeAddPatientModal() {
    document.getElementById('addPatientModal').style.display = 'none';
}

async function addPatient() {
    const form = document.getElementById('addPatientForm');
    const formData = new FormData(form);
    const data = Object.fromEntries(formData);
    
    try {
        const response = await fetch('/add_patient', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.success) {
            alert('Patient added successfully');
            closeAddPatientModal();
            location.reload(); // Refresh to show new patient
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while adding patient');
    }
}

// Utility functions
function updateStatus(message) {
    const statusElement = document.getElementById('statusValue');
    if (statusElement) {
        statusElement.textContent = message;
    }
}

// Initialize camera list on page load
if (document.getElementById('cameraSelect')) {
    populateCameraList();
}