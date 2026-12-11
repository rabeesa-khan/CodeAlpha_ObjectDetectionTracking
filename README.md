# CodeAlpha – Object Detection and Tracking

A real-time-style vehicle detection and tracking project built with **Python, YOLO11, OpenCV, and ByteTrack** as part of the CodeAlpha Artificial Intelligence Internship.

## Project Demo

🎥 **[View Tracking Demo Video](output_demo/tracking_demo.avi)**

The demo showcases vehicle detection, bounding boxes, class labels, confidence scores, and tracking IDs on video footage.

## Project Overview

This project detects and tracks multiple vehicles in video footage using the pretrained YOLO11n model and ByteTrack tracking algorithm.

Detected vehicles are displayed with bounding boxes, class labels, confidence scores, and unique tracking IDs. A Streamlit dashboard provides an interactive interface for running detection and tracking on uploaded videos.

## Features

- Vehicle detection using YOLO11n.
- Detects cars, motorcycles, buses, and trucks.
- Multi-object tracking using ByteTrack.
- Bounding boxes around detected vehicles.
- Class labels and confidence scores.
- Unique tracking IDs for detected vehicles.
- Interactive Streamlit dashboard.
- Video-based detection and tracking.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11n | Object detection |
| Ultralytics | YOLO framework |
| OpenCV | Video processing |
| ByteTrack | Multi-object tracking |
| Streamlit | Interactive dashboard |

## Project Structure

```text
CodeAlpha_ObjectDetectionTracking/
│
├── app.py
├── test_detection.py
├── test_tracking.py
├── custom_bytetrack.yaml
├── yolo11n.pt
├── bus.jpg
├── requirements.txt
├── README.md
├── .gitignore
│
└── output_demo/
    └── tracking_demo.avi
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rabeesa-khan/CodeAlpha_ObjectDetectionTracking.git
```

### 2. Open the Project Directory

```bash
cd CodeAlpha_ObjectDetectionTracking
```

### 3. Create a Virtual Environment (Recommended)

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

The pretrained YOLO11n model (`yolo11n.pt`) is included in this repository.

## How to Run

### Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the dashboard.

Upload a video, configure the detection settings, and run vehicle detection and tracking.

### Run the Object Detection Script

```bash
python test_detection.py
```

### Run the Object Tracking Script

```bash
python test_tracking.py
```

The tracking script uses the custom ByteTrack configuration provided in `custom_bytetrack.yaml`.

## Output

The system displays:

- Detected vehicle bounding boxes.
- Vehicle class labels.
- Detection confidence scores.
- Tracking IDs for detected objects.

Processed video output is saved by the scripts in the `runs/` directory.

## Internship

**Program:** Artificial Intelligence Internship  
**Organization:** CodeAlpha  
**Project:** Object Detection and Tracking  
**Intern:** Rabeesa

## Author

**Rabeesa**

GitHub: [@rabeesa-khan](https://github.com/rabeesa-khan)

**Repository:** [CodeAlpha_ObjectDetectionTracking](https://github.com/rabeesa-khan/CodeAlpha_ObjectDetectionTracking)