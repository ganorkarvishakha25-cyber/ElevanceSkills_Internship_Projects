
import streamlit as st
import mediapipe as mp
import cv2
import numpy as np
import os
from PIL import Image
from datetime import datetime

st.set_page_config(page_title="Sign Language Detection", layout="wide")

st.title("🤟 Sign Language Detection")
st.write("Detect hands and recognize basic hand gestures.")

# Time restriction: 6 PM to 10 PM
hour = datetime.now().hour

if not (18 <= hour < 22):
    st.warning("This application is available only between 6 PM and 10 PM.")
    st.stop()

# Model file path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "hand_landmarker.task"
)

# Check model exists
if not os.path.exists(MODEL_PATH):
    st.error("hand_landmarker.task file is missing from this folder.")
    st.stop()

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=2
)

@st.cache_resource
def load_hand_model():
    return HandLandmarker.create_from_options(options)

hand_model = load_hand_model()

# Hand landmark connections
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

def recognize_hand(image):
    rgb = np.array(image.convert("RGB"))
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = hand_model.detect(mp_image)
    output = rgb.copy()
    labels = []

    if not result.hand_landmarks:
        return output, "No hand detected", 0

    height, width, _ = output.shape

    for landmarks in result.hand_landmarks:
        points = []

        for lm in landmarks:
            x = int(lm.x * width)
            y = int(lm.y * height)
            points.append((x, y))

        # Draw hand skeleton
        for start, end in CONNECTIONS:
            cv2.line(
                output, points[start], points[end],
                (0, 255, 0), 3
            )

        for point in points:
            cv2.circle(output, point, 5, (255, 0, 0), -1)

        # Finger-up checks
        index_up = landmarks[8].y < landmarks[6].y
        middle_up = landmarks[12].y < landmarks[10].y
        ring_up = landmarks[16].y < landmarks[14].y
        pinky_up = landmarks[20].y < landmarks[18].y

        thumb_extended = abs(landmarks[4].x - landmarks[2].x) > 0.08

        count = sum([
            index_up,
            middle_up,
            ring_up,
            pinky_up
        ])

        if count == 4:
            gesture = "OPEN PALM"
        elif index_up and middle_up and not ring_up and not pinky_up:
            gesture = "PEACE"
        elif index_up and not middle_up and not ring_up and not pinky_up:
            gesture = "POINTING"
        elif count == 0 and thumb_extended:
            gesture = "THUMBS UP (APPROX.)"
        elif count == 0:
            gesture = "FIST"
        else:
            gesture = "UNKNOWN GESTURE"

        labels.append(gesture)

        # Bounding box
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        x1 = max(min(xs) - 20, 0)
        y1 = max(min(ys) - 20, 0)
        x2 = min(max(xs) + 20, width - 1)
        y2 = min(max(ys) + 20, height - 1)

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            output, gesture, (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 0, 0), 2
        )

    return output, ", ".join(labels), len(labels)

# User interface
mode = st.radio(
    "Choose input method",
    ["Upload Image", "Camera"],
    horizontal=True
)

if mode == "Upload Image":
    file = st.file_uploader(
        "Upload a hand gesture photo",
        type=["jpg", "jpeg", "png"]
    )

    if file:
        image = Image.open(file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Detect Gesture"):
            with st.spinner("Analyzing hand..."):
                output, gesture, hand_count = recognize_hand(image)

            st.image(output, caption="Detection Output", use_container_width=True)
            st.success(f"Recognized Gesture: {gesture}")
            st.metric("Hands Detected", hand_count)

elif mode == "Camera":
    picture = st.camera_input("Take a photo of your hand")

    if picture:
        image = Image.open(picture).convert("RGB")

        output, gesture, hand_count = recognize_hand(image)

        st.image(output, caption="Camera Detection", use_container_width=True)
        st.success(f"Recognized Gesture: {gesture}")
        st.metric("Hands Detected", hand_count)

st.caption("Prototype: recognizes a few basic hand gestures, not full sign-language sentences.")
