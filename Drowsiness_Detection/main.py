
import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Drowsiness Detection",
    page_icon="😴",
    layout="wide"
)

st.title("😴 Driver Drowsiness Detection System")
st.write("Detect faces and monitor visible eyes using computer vision.")

# ==================================
# SESSION STATE
# ==================================
if "closed_count" not in st.session_state:
    st.session_state.closed_count = 0

if "open_count" not in st.session_state:
    st.session_state.open_count = 0

if "total_captures" not in st.session_state:
    st.session_state.total_captures = 0

if "last_image" not in st.session_state:
    st.session_state.last_image = None

# ==================================
# LOAD HAAR CASCADE MODELS
# ==================================
face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"

face_detector = cv2.CascadeClassifier(face_path)
eye_detector = cv2.CascadeClassifier(eye_path)

if face_detector.empty() or eye_detector.empty():
    st.error("Could not load OpenCV detection models.")
    st.stop()

# ==================================
# SIDEBAR
# ==================================
st.sidebar.header("Detection Settings")

required_closed = st.sidebar.slider(
    "Consecutive closed-eye captures for warning",
    min_value=2,
    max_value=5,
    value=3
)

st.sidebar.info(
    "Capture a new webcam image each time to monitor eye visibility."
)

if st.sidebar.button("Reset Detection"):
    st.session_state.closed_count = 0
    st.session_state.open_count = 0
    st.session_state.total_captures = 0
    st.session_state.last_image = None
    st.rerun()

# ==================================
# CAMERA CAPTURE
# ==================================
st.header("1. Webcam Capture")

captured_image = st.camera_input("Take a webcam photo")

if captured_image is not None:

    image = Image.open(captured_image).convert("RGB")
    image_array = np.array(image)

    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    result_image = image_array.copy()

    eye_status = "No face detected"
    total_eyes = 0
    possible_closed = False

    # ==================================
    # FACE AND EYE DETECTION
    # ==================================
    if len(faces) > 0:

        for (x, y, w, h) in faces:

            face_gray = gray[y:y+h, x:x+w]

            eyes = eye_detector.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(15, 15)
            )

            total_eyes += len(eyes)

            if len(eyes) >= 2:
                eye_status = "Eyes visible"
                color = (0, 255, 0)

            elif len(eyes) == 1:
                eye_status = "One eye visible - check position"
                color = (255, 165, 0)

            else:
                eye_status = "Eyes not detected - possible closure or obstruction"
                color = (255, 0, 0)
                possible_closed = True

            # Draw face rectangle
            cv2.rectangle(
                result_image,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(
                    result_image,
                    (x+ex, y+ey),
                    (x+ex+ew, y+ey+eh),
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                result_image,
                eye_status,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        # Update consecutive capture counter
        st.session_state.total_captures += 1

        if possible_closed:
            st.session_state.closed_count += 1
            st.session_state.open_count = 0
        else:
            st.session_state.open_count += 1
            st.session_state.closed_count = 0

    else:
        st.session_state.closed_count = 0
        st.session_state.open_count = 0

    st.session_state.last_image = result_image

    # ==================================
    # DISPLAY RESULTS
    # ==================================
    st.header("2. Detection Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image_array,
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.image(
            result_image,
            caption="Face and Eye Detection",
            use_container_width=True
        )

    a, b, c = st.columns(3)

    a.metric("Faces Detected", len(faces))
    b.metric("Eyes Detected", total_eyes)
    c.metric("Image Captures", st.session_state.total_captures)

    st.subheader("3. Drowsiness Monitoring")

    if len(faces) == 0:
        st.warning("No face detected. Please capture another image.")

    elif st.session_state.closed_count >= required_closed:
        st.error("⚠️ POSSIBLE DROWSINESS DETECTED!")
        st.warning(
            "Eyes were not detected in several consecutive captures. "
            "Check lighting, camera position, and whether the eyes are obstructed."
        )

    elif possible_closed:
        st.warning(
            f"Eyes not detected. Consecutive captures: "
            f"{st.session_state.closed_count}"
        )

    elif total_eyes >= 2:
        st.success("Eyes are visible. No drowsiness warning from this capture.")

    else:
        st.info("Eye visibility is uncertain. Please adjust your camera.")

else:
    st.info("Allow camera access and capture a photo to begin detection.")

# ==================================
# DASHBOARD
# ==================================
st.header("4. Monitoring Dashboard")

m1, m2, m3 = st.columns(3)

m1.metric("Total Captures", st.session_state.total_captures)
m2.metric("Closed-eye / uncertain captures", st.session_state.closed_count)
m3.metric("Open-eye captures", st.session_state.open_count)

st.caption(
    "This is a basic image-by-image prototype, not continuous real-time monitoring. "
    "Failure to detect eyes does not prove that a person is asleep. "
    "Do not use this prototype to determine whether a driver is safe to drive."
)