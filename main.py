
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Car Colour Detection", page_icon="🚗", layout="wide")
st.title("🚗 Car Colour Detection System")
st.write("Detect cars, estimate car colours, and count people.")

@st.cache_resource
def load_model():
    path = os.path.join(os.path.dirname(__file__), "..", "yolov8n.pt")
    return YOLO(path)

model = load_model()


# -------- CAR COLOUR ESTIMATION --------
def detect_car_color(crop):
    if crop is None or crop.size == 0:
        return "Unknown"

    h, w = crop.shape[:2]

    # Ignore outer edges where background may be included
    crop = crop[int(h * 0.25):int(h * 0.75),
                 int(w * 0.20):int(w * 0.80)]

    if crop.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Exclude very dark pixels
    valid = val > 35
    if not np.any(valid):
        return "Black"

    hue = hue[valid]
    sat = sat[valid]
    val = val[valid]

    # Neutral colour detection
    neutral = sat < 40
    if np.mean(neutral) > 0.55:
        brightness = np.mean(val[neutral])
        if brightness > 190:
            return "White"
        elif brightness < 85:
            return "Black"
        return "Gray"

    # Count hue ranges for saturated pixels
    colorful = sat > 45
    hue = hue[colorful]

    if len(hue) == 0:
        return "Gray"

    counts = {
        "Red": np.sum((hue < 10) | (hue >= 170)),
        "Orange": np.sum((hue >= 10) & (hue < 20)),
        "Yellow": np.sum((hue >= 20) & (hue < 35)),
        "Green": np.sum((hue >= 35) & (hue < 85)),
        "Blue": np.sum((hue >= 85) & (hue < 130)),
        "Purple": np.sum((hue >= 130) & (hue < 170)),
    }

    colour = max(counts, key=counts.get)

    # If colour is weakly dominant, use neutral estimate
    if counts[colour] < len(hue) * 0.18:
        return "Gray"

    return colour


# -------- PROCESS FRAME --------
def process_frame(frame):
    results = model.predict(
        frame,
        conf=0.55,
        iou=0.45,
        max_det=12,
        verbose=False
    )

    output = frame.copy()
    car_count = 0
    person_count = 0
    blue_count = 0
    other_count = 0

    h, w = frame.shape[:2]

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            # PERSON
            if class_id == 0:
                person_count += 1
                color = (0, 255, 0)
                label = "Person"

            # CAR
            elif class_id == 2:
                car_count += 1

                crop = frame[y1:y2, x1:x2]
                car_color = detect_car_color(crop)

                if car_color == "Blue":
                    color = (0, 0, 255)  # Red box
                    blue_count += 1
                    label = "Blue car"
                else:
                    color = (255, 0, 0)  # Blue box
                    other_count += 1
                    label = f"{car_color} car"

            else:
                continue

            # Thin box
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Small label
            cv2.putText(
                output,
                label,
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA
            )

    return output, car_count, person_count, blue_count, other_count

            # Draw box
              cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Draw smaller label
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            thickness = 1
            (tw, th), base = cv2.getTextSize(label, font, scale, thickness)

            label_y = y1 if y1 > th + 8 else min(y1 + th + 8, h - 1)

            cv2.rectangle(
                output,
                (x1, label_y - th - 6),
                (min(x1 + tw + 6, w - 1), label_y + base),
                color,
                -1
            )

            cv2.putText(
                output, label, (x1 + 3, label_y - 3),
                font, scale, (255, 255, 255),
                thickness, cv2.LINE_AA
            )

    return output, car_count, person_count, blue_count, other_count


# -------- DETECTION MODE --------
mode = st.radio("Detection Mode", ["Image Detection", "Video Detection"],
                 horizontal=True)

# -------- IMAGE MODE --------
if mode == "Image Detection":
    uploaded = st.file_uploader("Upload traffic image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        st.subheader("Original Image")
        st.image(image, width="stretch")

        if st.button("Detect Cars and People"):
            output, cars, people, blue, other = process_frame(frame)
            output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

            st.subheader("Detection Result")
            st.image(output, width="stretch")

            a, b, c, d = st.columns(4)
            a.metric("Total Cars", cars)
            b.metric("People", people)
            c.metric("Blue Cars", blue)
            d.metric("Other Cars", other)


# -------- VIDEO MODE --------
elif mode == "Video Detection":
    uploaded_video = st.file_uploader("Upload traffic video", type=["mp4", "avi", "mov"])

    if uploaded_video:
        st.video(uploaded_video)

        if st.button("Process Traffic Video"):
            in_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            in_file.write(uploaded_video.getvalue())
            in_file.close()

            cap = cv2.VideoCapture(in_file.name)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0:
                fps = 20

            out_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            out_path = out_file.name
            out_file.close()

            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                fps, (width, height)
            )

            progress = st.progress(0)
            status = st.empty()

            frame_num = 0
            cars_total = people_total = blue_total = other_total = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                output, cars, people, blue, other = process_frame(frame)
                writer.write(output)

                cars_total += cars
                people_total += people
                blue_total += blue
                other_total += other

                frame_num += 1

                if total > 0:
                    progress.progress(min(frame_num / total, 1.0))
                status.write(f"Processing frame {frame_num} of {total}")

            cap.release()
            writer.release()

            status.success("Video processing finished!")

            with open(out_path, "rb") as f:
                video_data = f.read()

            st.subheader("Processed Video")
            st.video(video_data)

            st.subheader("Video Detection Summary")
            a, b, c, d = st.columns(4)
            a.metric("Car detections", cars_total)
            b.metric("Person detections", people_total)
            c.metric("Blue car detections", blue_total)
            d.metric("Other car detections", other_total)

            st.caption("Video counts are summed across frames, not unique vehicles.")

            try:
                os.remove(in_file.name)
                os.remove(out_path)
            except OSError:
                pass
