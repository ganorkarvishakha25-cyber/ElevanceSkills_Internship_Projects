
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

st.set_page_config(page_title="Nationality Detection", page_icon="🌍", layout="wide")

st.title("🌍 Nationality Detection & Visual Analysis")
st.write("Upload an image, select a country, and analyze visual features.")

countries = {
    "India": {"Capital": "New Delhi", "Currency": "Indian Rupee (INR)", "Continent": "Asia"},
    "USA": {"Capital": "Washington, D.C.", "Currency": "US Dollar (USD)", "Continent": "North America"},
    "United Kingdom": {"Capital": "London", "Currency": "Pound Sterling (GBP)", "Continent": "Europe"},
    "Canada": {"Capital": "Ottawa", "Currency": "Canadian Dollar (CAD)", "Continent": "North America"},
    "Japan": {"Capital": "Tokyo", "Currency": "Japanese Yen (JPY)", "Continent": "Asia"},
    "France": {"Capital": "Paris", "Currency": "Euro (EUR)", "Continent": "Europe"},
    "Germany": {"Capital": "Berlin", "Currency": "Euro (EUR)", "Continent": "Europe"},
    "Australia": {"Capital": "Canberra", "Currency": "Australian Dollar (AUD)", "Continent": "Oceania"},
    "Brazil": {"Capital": "Brasilia", "Currency": "Brazilian Real (BRL)", "Continent": "South America"},
    "China": {"Capital": "Beijing", "Currency": "Chinese Yuan (CNY)", "Continent": "Asia"},
    "Italy": {"Capital": "Rome", "Currency": "Euro (EUR)", "Continent": "Europe"},
    "Mexico": {"Capital": "Mexico City", "Currency": "Mexican Peso (MXN)", "Continent": "North America"},
    "South Korea": {"Capital": "Seoul", "Currency": "South Korean Won (KRW)", "Continent": "Asia"},
    "Russia": {"Capital": "Moscow", "Currency": "Russian Ruble (RUB)", "Continent": "Europe/Asia"},
    "Spain": {"Capital": "Madrid", "Currency": "Euro (EUR)", "Continent": "Europe"},
    "UAE": {"Capital": "Abu Dhabi", "Currency": "UAE Dirham (AED)", "Continent": "Asia"},
    "Nepal": {"Capital": "Kathmandu", "Currency": "Nepalese Rupee (NPR)", "Continent": "Asia"},
    "Sri Lanka": {"Capital": "Sri Jayawardenepura Kotte", "Currency": "Sri Lankan Rupee (LKR)", "Continent": "Asia"},
    "Singapore": {"Capital": "Singapore", "Currency": "Singapore Dollar (SGD)", "Continent": "Asia"},
    "Thailand": {"Capital": "Bangkok", "Currency": "Thai Baht (THB)", "Continent": "Asia"}
}

uploaded_file = st.file_uploader("Upload a person's image", type=["jpg", "jpeg", "png"])

selected_country = st.selectbox("Select country", list(countries.keys()))

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)
    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    st.subheader("Image Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    # Face detection
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    face_image = image_array.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(face_image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    with col2:
        st.image(face_image, caption="Face Detection", use_container_width=True)

    st.subheader("Detection Results")

    r1, r2, r3 = st.columns(3)
    r1.metric("Faces detected", len(faces))
    r2.metric("Image width", f"{image.width} px")
    r3.metric("Image height", f"{image.height} px")

    # ===============================
    # COLOR ANALYSIS
    # ===============================
    st.subheader("🎨 Color Analysis Graph")

    # Calculate mean RGB values
    avg_colors = np.mean(image_array, axis=(0, 1))

    red = float(avg_colors[0])
    green = float(avg_colors[1])
    blue = float(avg_colors[2])

    # Convert values into percentages
    total = red + green + blue

    if total > 0:
        red_percent = (red / total) * 100
        green_percent = (green / total) * 100
        blue_percent = (blue / total) * 100
    else:
        red_percent = green_percent = blue_percent = 0

    # Display color values
    c1, c2, c3 = st.columns(3)
    c1.metric("Red", f"{red_percent:.1f}%")
    c2.metric("Green", f"{green_percent:.1f}%")
    c3.metric("Blue", f"{blue_percent:.1f}%")

    # Create graph
    color_data = pd.DataFrame(
        {
            "Percentage": [red_percent, green_percent, blue_percent]
        },
        index=["Red", "Green", "Blue"]
    )

    st.bar_chart(color_data, y="Percentage", color=["#FF4B4B"])

    # Approximate dominant color tone using HSV
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    height, width = image_array.shape[:2]

    y1 = int(height * 0.50)
    y2 = int(height * 0.90)
    x1 = int(width * 0.30)
    x2 = int(width * 0.70)

    clothing_region = hsv[y1:y2, x1:x2]

    if clothing_region.size > 0:

        mean_hue = np.mean(clothing_region[:, :, 0])
        mean_sat = np.mean(clothing_region[:, :, 1])
        mean_val = np.mean(clothing_region[:, :, 2])

        if mean_val < 50:
            color_name = "Black / very dark"
        elif mean_sat < 35 and mean_val > 200:
            color_name = "White / light grey"
        elif mean_sat < 50:
            color_name = "Grey / neutral"
        elif mean_hue < 10 or mean_hue > 170:
            color_name = "Red / pink tone"
        elif mean_hue < 25:
            color_name = "Orange / brown tone"
        elif mean_hue < 35:
            color_name = "Yellow tone"
        elif mean_hue < 85:
            color_name = "Green tone"
        elif mean_hue < 130:
            color_name = "Blue tone"
        elif mean_hue < 160:
            color_name = "Purple tone"
        else:
            color_name = "Mixed color"

        st.info(f"Approximate central-region color: {color_name}")

    # Country information
    st.subheader("🌎 Selected Country Information")

    info = countries[selected_country]

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected Country", selected_country)
    c2.metric("Capital", info["Capital"])
    c3.metric("Continent", info["Continent"])

    st.write("**Currency:**", info["Currency"])

    st.success("Analysis completed successfully!")

    st.caption(
        "Country information is based on your selection. "
        "Face detection and color analysis do not identify nationality or identity."
    )

else:
    st.info("Upload an image to start the analysis.")
    st.write("Select a country above to view its information.")
