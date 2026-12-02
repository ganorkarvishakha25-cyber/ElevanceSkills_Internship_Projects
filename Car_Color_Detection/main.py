
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from ultralytics import YOLO

# ================= PAGE SETTINGS =================
st.set_page_config(
    page_title="Car Colour Detection System",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Colour Detection System")
st.write("Detect cars, classify car colours, and count people.")

# ================= LOAD YOLO MODEL =================
@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "yolov8n.pt"
    )
    return YOLO(model_path)

model = load_model()

# ================= CAR COLOUR DETECTION =================
def detect_car_color(crop):

    if crop is None or crop.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    h, w = hsv.shape[:2]

    # Use center area of car
    hsv = hsv[
        int(h * 0.2):int(h * 0.8),
        int(w * 0.2):int(w * 0.8)
    ]

    if hsv.size == 0:
        return "Unknown"

    pixels = hsv.reshape(-1, 3)

    hue = pixels[:, 0]
    saturation = pixels[:, 1]
    value = pixels[:, 2]

    # Ignore very dark pixels
    valid = value > 35

    if not np.any(valid):
        return "Black"

    hue = hue[valid]
    saturation = saturation[valid]
    value = value[valid]

    avg_saturation = np.mean(saturation)
    avg_value = np.mean(value)

    # Black, white, and gray detection
    if avg_value < 60:
        return "Black"

    if avg_saturation < 35:
        if avg_value > 190:
            return "White"
        elif avg_value < 120:
            return "Black"
        else:
            return "Gray"

    avg_hue = np.mean(hue)

    # Approximate colour classification
    if avg_hue < 5 or avg_hue >= 170:
        return "Red"
    elif avg_hue < 15:
        return "Orange"
    elif avg_hue < 25:
        return "Yellow"
    elif avg_hue < 35:
        return "Brown"
    elif avg_hue < 85:
        return "Green"
    elif avg_hue < 130:
        return "Blue"
    else:
        return "Purple"


# ================= PROCESS IMAGE / VIDEO FRAME =================
def process_frame(frame):

    results = model.predict(
        frame,
        conf=0.45,
        iou=0.50,
        max_det=20,
        verbose=False
    )

    car_count = 0
    person_count = 0
    blue_car_count = 0
    other_car_count = 0

    output = frame.copy()

    h, w = frame.shape[:2]

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Keep box coordinates inside image
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            # -------- PERSON DETECTION --------
            if class_id == 0:

                person_count += 1
                color = (0, 255, 0)
                label = f"Person {confidence:.0%}"

            # -------- CAR DETECTION --------
            elif class_id == 2:

                car_count += 1

                crop = frame[y1:y2, x1:x2]
                car_color = detect_car_color(crop)

                # Blue car: RED box
                if car_color == "Blue":

                    color = (0, 0, 255)
                    blue_car_count += 1

                # Other cars: BLUE box
                else:

                    color = (255, 0, 0)
                    other_car_count += 1

                label = f"{car_color} Car {confidence:.0%}"

            else:
                continue

            # -------- DRAW BOX --------
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # -------- LABEL SETTINGS --------
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1

            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )

            label_y = max(y1, text_h + 8)

            # Label background
            cv2.rectangle(
                output,
                (x1, label_y - text_h - 8),
                (min(x1 + text_w + 6, w - 1), label_y + baseline),
                color,
                -1
            )

            # White label text
            cv2.putText(
                output,
                label,
                (x1 + 3, label_y - 3),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

    return output, car_count, person_count, blue_car_count, other_car_count


# ================= SELECT MODE =================
mode = st.radio(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"],
    horizontal=True
)


# ================= IMAGE DETECTION =================
if mode == "Image Detection":

    uploaded_image = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")
        image_array = np.array(image)

        frame = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Original Image")
        st.image(image, width="stretch")

        if st.button("Detect Cars and People"):

            output, cars, people, blue_cars, other_cars = process_frame(frame)

            output_rgb = cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )

            st.subheader("Detection Result")
            st.image(output_rgb, width="stretch")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Cars", cars)
            col2.metric("People", people)
            col3.metric("Blue Cars", blue_cars)
            col4.metric("Other Cars", other_cars)


# ================= VIDEO DETECTION =================
elif mode == "Video Detection":

    uploaded_video = st.file_uploader(
        "Upload traffic video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("Process Traffic Video"):

            input_temp = tempfile.NamedTemporaryFile(
                suffix=".mp4",
                delete=False
            )

            input_temp.write(uploaded_video.getvalue())
            input_temp.close()

            cap = cv2.VideoCapture(input_temp.name)

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0:
                fps = 20

            output_temp = tempfile.NamedTemporaryFile(
                suffix=".mp4",
                delete=False
            )

            output_path = output_temp.name
            output_temp.close()

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                output_path,
                fourcc,
                fps,
                (width, height)
            )

            progress = st.progress(0)
            status = st.empty()

            frame_number = 0

            total_car_detections = 0
            total_person_detections = 0
            total_blue_car_detections = 0
            total_other_car_detections = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                output, cars, people, blue_cars, other_cars = process_frame(frame)

                writer.write(output)

                total_car_detections += cars
                total_person_detections += people
                total_blue_car_detections += blue_cars
                total_other_car_detections += other_cars

                frame_number += 1

                if total_frames > 0:

                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )

                status.write(
                    f"Processing frame {frame_number} / {total_frames}"
                )

            cap.release()
            writer.release()

            progress.progress(1.0)
            status.success("Video processing completed!")

            # Display processed video
            with open(output_path, "rb") as f:
                video_bytes = f.read()

            st.subheader("Processed Traffic Video")
            st.video(video_bytes)

            st.subheader("Video Detection Statistics")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Car Detections", total_car_detections)
            col2.metric("Person Detections", total_person_detections)
            col3.metric("Blue Car Detections", total_blue_car_detections)
            col4.metric("Other Car Detections", total_other_car_detections)

            st.info(
                "Counts are detections across video frames, "
                "not unique vehicles or people."
            )

            # Cleanup temporary files
            try:
                os.remove(input_temp.name)
                os.remove(output_path)
            except Exception:
                pass
