
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).parent

CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
MODEL_PATH = BASE_DIR / "emotion-ferplus-8.onnx"

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="wide"
)

st.title("😊 Real-Time Emotion Detection")
st.write("Upload an image or capture a webcam photo to analyze facial expressions.")

# Emotion labels used by the FER+ model
EMOTIONS = [
    "Neutral",
    "Happy",
    "Surprise",
    "Sad",
    "Angry",
    "Disgust",
    "Fear",
    "Contempt"
]

@st.cache_resource
def load_models():
    face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))

    if face_detector.empty():
        raise ValueError("Face detection model could not be loaded.")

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

    for (x, y, w, h) in faces:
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

        # Convert model scores to probabilities
        exp_scores = np.exp(predictions - np.max(predictions))
        probabilities = exp_scores / np.sum(exp_scores)

        index = int(np.argmax(probabilities))
        emotion = EMOTIONS[index]
        confidence = float(probabilities[index]) * 100

        results.append({
            "box": (x, y, w, h),
            "emotion": emotion,
            "confidence": confidence,
            "scores": probabilities
        })

    return image_array, results


# Sidebar
st.sidebar.header("Project Information")
st.sidebar.write("Model: FER+ ONNX")
st.sidebar.write("Face detection: OpenCV Haar Cascade")
st.sidebar.write("Expressions: 8 categories")

option = st.radio(
    "Choose input method:",
    ["Upload Image", "Webcam Capture"]
)

uploaded_image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        uploaded_image = Image.open(uploaded_file).convert("RGB")

else:
    camera_image = st.camera_input("Take a webcam photo")

    if camera_image is not None:
        uploaded_image = Image.open(camera_image).convert("RGB")


if uploaded_image is not None:

    try:
        original, results = detect_emotion(uploaded_image)

        output = original.copy()

        if len(results) == 0:
            st.warning("No face detected. Try another image with a clear face.")

        for result in results:
            x, y, w, h = result["box"]
            emotion = result["emotion"]
            confidence = result["confidence"]

            cv2.rectangle(
                output,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            label = f"{emotion}: {confidence:.1f}%"

            cv2.putText(
                output,
                label,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        st.subheader("Detection Result")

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
                caption="Emotion Detection",
                use_container_width=True
            )

        if results:
            st.subheader("Expression Predictions")

            for i, result in enumerate(results, start=1):
                st.write(
                    f"Face {i}: **{result['emotion']}** "
                    f"({result['confidence']:.2f}%)"
                )

                chart_data = {
                    "Expression": EMOTIONS,
                    "Score": result["scores"] * 100
                }

                st.bar_chart(
                    chart_data,
                    x="Expression",
                    y="Score"
                )

        st.info(
            "These are experimental facial-expression predictions. "
            "They do not reliably reveal a person's actual emotional state."
        )

    except Exception as error:
        st.error(f"Error: {error}")

else:
    st.info("Upload an image or take a webcam photo to begin.")
