
# ElevanceSkills Internship Projects

## Main Project: Emotional Detector

**Company:** ElevanceSkills  
**Project:** Emotional Detector  
**Domain:** Artificial Intelligence and Machine Learning  
**Technologies:** Python, Streamlit, OpenCV, NumPy, FER+ ONNX

## Project Overview

The Emotional Detector is a facial expression detection application. It detects faces in uploaded images or webcam photographs and predicts facial expressions using a pretrained FER+ ONNX model.

## Features

- Upload an image for expression detection.
- Capture a photograph using a webcam.
- Detect faces using OpenCV Haar Cascade.
- Predict eight facial expression categories.
- Display confidence scores and expression charts.
- Set a confidence threshold.
- View detection results in a table.
- Download results as a CSV file.
- Download the annotated detection image.

## Expression Categories

Neutral, Happy, Surprise, Sad, Angry, Disgust, Fear and Contempt.

## Screenshots

### 1. Main Application
![Main Application](Emotion_Detector_Screenshots/01_Main_Application.png)

### 2. Face Detection
![Face Detection](Emotion_Detector_Screenshots/02_Face_Detection.png)

### 3. Emotion Results
![Emotion Results](Emotion_Detector_Screenshots/03_Emotion_Results.png)

### 4. Emotion Score Chart
![Emotion Score Chart](Emotion_Detector_Screenshots/04_Emotion_Score_Chart.png)

### 5. CSV Download
![CSV Download](Emotion_Detector_Screenshots/05_CSV_Download.png)

### 6. Annotated Image
![Annotated Image](Emotion_Detector_Screenshots/06_Annotated_Image.png)

### 7. Webcam Capture
![Webcam Capture](Emotion_Detector_Screenshots/07_Webcam_Capture.png)

## How to Run

Install the required packages:

```bash
pip install streamlit opencv-python numpy pillow
```

Run the application from the project root:
```bash
streamlit run Emotion_Detection/main.py
```

## Model and Limitations

This project uses a pretrained FER+ ONNX model and OpenCV Haar Cascade for face detection.

The predictions are experimental estimates of facial expressions. They do not establish a person's actual emotional state. The model has not been custom-trained as part of this project.

## Additional Internship Applications

- Animal Detection
- Attendance System
- Car Colour Detection
- Drowsiness Detection
- Nationality Detection
- Sign Language Detection

## GitHub Repository

https://github.com/ganorkarvishakha25-cyber/ElevanceSkills_Internship_Projects
