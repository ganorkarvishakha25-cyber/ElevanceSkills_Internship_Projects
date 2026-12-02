
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
from datetime import datetime, time
from PIL import Image

st.set_page_config(page_title="Attendance System", page_icon="🎓", layout="wide")

st.title("🎓 Smart Student Attendance System")
st.write("Face detection based attendance recording prototype")

# =====================================
# FILE SETUP
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STUDENTS_FILE = os.path.join(BASE_DIR, "students.csv")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")

student_columns = ["Student_ID", "Student_Name"]

attendance_columns = [
    "Student_ID",
    "Student_Name",
    "Date",
    "Time",
    "Status",
    "Mode"
]

# =====================================
# CREATE CSV FILES IF MISSING OR EMPTY
# =====================================
if not os.path.exists(STUDENTS_FILE) or os.path.getsize(STUDENTS_FILE) == 0:
    pd.DataFrame(columns=student_columns).to_csv(STUDENTS_FILE, index=False)

if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
    pd.DataFrame(columns=attendance_columns).to_csv(ATTENDANCE_FILE, index=False)

# =====================================
# LOAD CSV FILES SAFELY
# =====================================
try:
    students = pd.read_csv(STUDENTS_FILE)
except (pd.errors.EmptyDataError, FileNotFoundError):
    students = pd.DataFrame(columns=student_columns)

try:
    attendance = pd.read_csv(ATTENDANCE_FILE)
except (pd.errors.EmptyDataError, FileNotFoundError):
    attendance = pd.DataFrame(columns=attendance_columns)

# Ensure required columns exist
for column in student_columns:
    if column not in students.columns:
        students[column] = ""

for column in attendance_columns:
    if column not in attendance.columns:
        attendance[column] = ""

students = students[student_columns]
attendance = attendance[attendance_columns]

# =====================================
# TIME RESTRICTION
# =====================================
current_time = datetime.now().time()

start_time = time(9, 30)
end_time = time(10, 0)

time_allowed = start_time <= current_time <= end_time

# =====================================
# SIDEBAR
# =====================================
st.sidebar.header("⚙️ Settings")

demo_mode = st.sidebar.checkbox("Enable Demo Mode (Testing)")

st.sidebar.write("Attendance Time:")
st.sidebar.write("9:30 AM – 10:00 AM")

if time_allowed:
    st.sidebar.success("Attendance time is active")
elif demo_mode:
    st.sidebar.warning("Demo mode enabled")
else:
    st.sidebar.error("Attendance time is closed")

# =====================================
# STUDENT REGISTRATION
# =====================================
st.header("1. Student Registration")

with st.expander("Register a new student", expanded=True):

    new_id = st.text_input("Student ID", placeholder="Example: ST001")
    new_name = st.text_input("Student Name", placeholder="Enter student name")

    if st.button("Register Student"):

        new_id = new_id.strip()
        new_name = new_name.strip()

        if new_id and new_name:

            if new_id in students["Student_ID"].astype(str).values:
                st.warning("Student ID already exists.")

            else:
                new_student = pd.DataFrame([{
                    "Student_ID": new_id,
                    "Student_Name": new_name
                }])

                students = pd.concat(
                    [students, new_student],
                    ignore_index=True
                )

                students.to_csv(STUDENTS_FILE, index=False)

                st.success("Student registered successfully!")
                st.rerun()

        else:
            st.error("Please enter Student ID and Student Name.")

# =====================================
# DISPLAY REGISTERED STUDENTS
# =====================================
st.subheader("📋 Registered Students")

if not students.empty:
    st.dataframe(students, use_container_width=True)
else:
    st.info("No students registered yet.")

# =====================================
# ATTENDANCE CAPTURE
# =====================================
st.header("2. Capture Attendance")

if not students.empty:

    student_names = students["Student_Name"].astype(str).tolist()

    selected_student = st.selectbox(
        "Select Student",
        student_names
    )

    captured_image = st.camera_input("Capture student photo")

    if captured_image is not None:

        image = Image.open(captured_image).convert("RGB")
        image_array = np.array(image)

        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

        face_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        face_detector = cv2.CascadeClassifier(face_path)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        result_image = image_array.copy()

        for (x, y, w, h) in faces:

            cv2.rectangle(
                result_image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Captured Image",
                use_container_width=True
            )

        with col2:
            st.image(
                result_image,
                caption="Face Detection",
                use_container_width=True
            )

        st.metric("Faces Detected", len(faces))

        if len(faces) > 0:

            st.success("Face detected successfully!")

            if st.button("Mark Attendance"):

                current_dt = datetime.now()

                if not time_allowed and not demo_mode:

                    st.error(
                        "Attendance is allowed only between "
                        "9:30 AM and 10:00 AM."
                    )

                else:

                    selected_row = students[
                        students["Student_Name"] == selected_student
                    ].iloc[0]

                    student_id = str(selected_row["Student_ID"])
                    student_name = str(selected_row["Student_Name"])

                    today = current_dt.strftime("%Y-%m-%d")

                    attendance = pd.read_csv(ATTENDANCE_FILE)

                    # Check duplicate attendance
                    already_marked = (
                        (attendance["Student_ID"].astype(str) == student_id)
                        & (attendance["Date"].astype(str) == today)
                    ).any()

                    if already_marked:

                        st.warning(
                            "Attendance is already marked for this student today."
                            )

                    else:

                        mode = "Demo" if not time_allowed else "Regular"

                        new_record = pd.DataFrame([{
                            "Student_ID": student_id,
                            "Student_Name": student_name,
                            "Date": today,
                            "Time": current_dt.strftime("%H:%M:%S"),
                            "Status": "Present",
                            "Mode": mode
                        }])

                        attendance = pd.concat(
                            [attendance, new_record],
                            ignore_index=True
                        )

                        attendance.to_csv(
                            ATTENDANCE_FILE,
                            index=False
                        )

                        st.success(
                            f"Attendance marked for {student_name}!"
                        )

                        st.rerun()

        else:
            st.warning(
                "No face detected. Please capture another photo."
            )

else:
    st.warning(
        "Please register at least one student first."
    )

# =====================================
# ATTENDANCE RECORDS
# =====================================
st.header("3. Attendance Records")

try:
    attendance = pd.read_csv(ATTENDANCE_FILE)
except pd.errors.EmptyDataError:
    attendance = pd.DataFrame(columns=attendance_columns)

if not attendance.empty:

    st.dataframe(attendance, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Attendance Records",
            len(attendance)
        )

    with col2:
        today = datetime.now().strftime("%Y-%m-%d")

        present_today = attendance[
            attendance["Date"].astype(str) == today
        ]["Student_ID"].nunique()

        st.metric(
            "Students Present Today",
            present_today
        )

    csv_data = attendance.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Attendance CSV",
        data=csv_data,
        file_name="attendance_records.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Attendance records will appear here after marking attendance."
    )

# =====================================
# FOOTER
# =====================================
st.divider()

st.caption(
    "Prototype: This application detects faces but does not verify student identity. "
    "Student identity is selected manually. Demo Mode is for testing purposes."
)
