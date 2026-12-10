
import streamlit as st
import cv2
import numpy as np
import csv
import io
from PIL import Image
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
MODEL_PATH = BASE_DIR / "emotion-ferplus-8.onnx"

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="wide"
)

EMOTIONS = [
    "Neutral", "Happy", "Surprise", "Sad",
    "Angry", "Disgust", "Fear", "Contempt"
]

st.title("😊 Real-Time Facial Expression Detection")
st.write(
    "Upload an image or capture a webcam photo "
    "to analyze facial expressions."
)

@st.cache_resource
def load_models():
    if not CASCADE_PATH.exists():
        raise FileNotFoundError("Face detection XML file is missing.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("FER+ ONNX model file is missing.")

    face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))

    if face_detector.empty():
        raise ValueError("Could not load face detection model.")

    emotion_model = cv2.dnn.readNetFromONNX(str(MODEL_PATH))

    return face_detector, emotion_model


def detect_emotion(image):
    face_detector, emotion_model = load_models()

    image_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    results = []

    for x, y, w, h in faces:
        face = gray[y:y+h, x:x+w]
        resized = cv2.resize(face, (64, 64))

        blob = cv2.dnn.blobFromImage(
                  resized,
                  scalefactor=1.0 / 255.0,
                  size=(64, 64),
                  mean=(0, 0, 0),
                  swapRB=False,
                  crop=False
              )

        emotion_model.setInput(blob)
        predictions = emotion_model.forward().flatten()

        exp_scores = np.exp(predictions - np.max(predictions))
        probabilities = exp_scores / np.sum(exp_scores)

        index = int(np.argmax(probabilities))

        results.append({
            "box": (int(x), int(y), int(w), int(h)),
            "emotion": EMOTIONS[index],
            "confidence": float(probabilities[index]) * 100,
            "scores": probabilities
        })

    return image_array, results


# Sidebar settings
st.sidebar.header("⚙️ Project Settings")

st.sidebar.write("Model: FER+ ONNX")
st.sidebar.write("Face Detection: OpenCV Haar Cascade")
st.sidebar.write("Expression Categories: 8")

confidence_threshold = st.sidebar.slider(
    "Confidence threshold (%)",
    min_value=0,
    max_value=100,
    value=0,
    step=5
)

st.sidebar.info(
    "The confidence threshold highlights predictions "
    "that meet the selected score. It does not verify "
    "a person's actual emotional state."
)

# Input selection
option = st.radio(
    "Choose input method:",
    ["Upload Image", "Webcam Capture"],
    horizontal=True
)

uploaded_image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("Could not read this image. Please upload another.")

else:
    camera_image = st.camera_input("Take a webcam photo")

    if camera_image is not None:
        try:
            uploaded_image = Image.open(camera_image).convert("RGB")
        except Exception:
            st.error("Could not read the webcam image.")

# Process image
if uploaded_image is not None:

    try:
        original, results = detect_emotion(uploaded_image)
        output = original.copy()

        st.subheader("📊 Detection Summary")

        total_faces = len(results)
        st.metric("Total Faces Detected", total_faces)

        if total_faces == 0:
            st.warning(
                "No face detected. Try another image "
                "with a clear and visible face."
            )

        # Draw detection boxes
        for result in results:
            x, y, w, h = result["box"]
            emotion = result["emotion"]
            confidence = result["confidence"]

            if confidence >= confidence_threshold:
                box_color = (0, 200, 0)
            else:
                box_color = (0, 165, 255)

            cv2.rectangle(
                output,
                (x, y),
                (x+w, y+h),
                box_color,
                2
            )

            label = f"{emotion}: {confidence:.1f}%"

            cv2.putText(
                output,
                label,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                box_color,
                2
            )

        # Display images
        st.subheader("🖼️ Detection Result")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                output,
                caption="Expression Detection Result",
                use_container_width=True
            )

        if results:
            st.subheader("😊 Expression Predictions")

            table_rows = []

            for i, result in enumerate(results, start=1):
                emotion = result["emotion"]
                confidence = result["confidence"]

                table_rows.append({
                    "Face": i,
                    "Expression": emotion,
                    "Confidence (%)": round(confidence, 2),
                    "Meets Threshold": (
                        "Yes" if confidence >= confidence_threshold else "No"
                    )
                })

                with st.expander(f"Face {i}: {emotion}"):
                    st.write(f"Confidence: {confidence:.2f}%")

                    chart_data = {
                        "Expression": EMOTIONS,
                        "Score": result["scores"] * 100
                    }

                    st.bar_chart(
                        chart_data,
                        x="Expression",
                        y="Score"
                    )

            st.subheader("📋 Results Table")
            st.dataframe(table_rows, use_container_width=True)

            # Download CSV
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(
                csv_buffer,
                fieldnames=[
                    "Face",
                    "Expression",
                    "Confidence (%)",
                    "Meets Threshold"
                ]
            )

            writer.writeheader()
            writer.writerows(table_rows)

            st.download_button(
                label="⬇️ Download Results as CSV",
                data=csv_buffer.getvalue(),
                file_name="emotion_detection_results.csv",
                mime="text/csv"
            )

            # Download annotated image
            success, encoded_image = cv2.imencode(
                ".png",
                cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            )

            if success:
                st.download_button(
                    label="⬇️ Download Detected Image",
                    data=encoded_image.tobytes(),
                    file_name="emotion_detection_result.png",
                    mime="image/png"
                )

        st.info(
            "Note: This application estimates facial expressions "
            "using a pretrained model. Predictions are experimental "
            "and cannot reliably identify a person's actual emotional state."
        )

    except Exception as error:
        st.error(f"Something went wrong: {error}")

else:
    st.info("Upload an image or take a webcam photo to begin.")
