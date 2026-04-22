import streamlit as st
import cv2
import mediapipe as mp
import time
from ultralytics import YOLO

# ------------------ STREAMLIT SETTINGS ------------------
st.set_page_config(page_title="Smart Driver Monitoring", layout="wide")
st.title(" Smart Driver Monitoring System")

# ------------------ YOLO MODEL ------------------
yolo_model = YOLO("yolov8n.pt")  # Pre-trained YOLOv8 model
PHONE_CLASS_ID = 67       # COCO cellphone class
SEATBELT_CLASS_ID = 0     # Placeholder (replace with custom seatbelt model)
PHONE_DISTANCE = 120

# ------------------ MEDIAPIPE ------------------
# mp_face = mp.solutions.face_mesh
# face_mesh = mp_face.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EYE_THRESHOLD = 8
DROWSY_TIME = 2

eye_closed_start_time = None
drowsy_alert_played = False

phone_frame_count = 0
phone_alert_played = False

seatbelt_frame_count = 0
seatbelt_alert_played = False

# ------------------ STREAMLIT PLACEHOLDERS ------------------
frame_placeholder = st.empty()
alert_placeholder = st.empty()
snapshot_button = st.button("Take Snapshot")

# ------------------ CAMERA ------------------
cap = cv2.VideoCapture(0)

start = st.button("Start Camera")
if start:
    while True:
        ret, frame = cap.read()
        if not ret:
            st.warning("Cannot access camera")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        alerts = []

        # ------------------ FACE FEATURES ------------------
        face_results = face_mesh.process(rgb)
        if face_results.multi_face_landmarks:
            face = face_results.multi_face_landmarks[0]

            # HEAD DIRECTION
            nose_x = int(face.landmark[1].x * w)
            if nose_x < w * 0.4:
                head_text = "LOOKING LEFT"
                head_color = (255, 0, 0)
            elif nose_x > w * 0.6:
                head_text = "LOOKING RIGHT"
                head_color = (255, 0, 0)
            else:
                head_text = "LOOKING FORWARD"
                head_color = (0, 255, 0)
            cv2.putText(frame, head_text, (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, head_color, 2)

            # DROWSINESS
            left_eye_y = [int(face.landmark[i].y * h) for i in LEFT_EYE]
            right_eye_y = [int(face.landmark[i].y * h) for i in RIGHT_EYE]
            eye_opening = ((max(left_eye_y) - min(left_eye_y)) +
                           (max(right_eye_y) - min(right_eye_y))) / 2
            cv2.putText(frame, f"EYE: {int(eye_opening)}",
                        (30, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 0), 2)

            if eye_opening < EYE_THRESHOLD:
                if eye_closed_start_time is None:
                    eye_closed_start_time = time.time()
                if time.time() - eye_closed_start_time >= DROWSY_TIME:
                    cv2.putText(frame, "DROWSINESS ALERT!", (30, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    alerts.append(" Drowsiness Alert!")
            else:
                eye_closed_start_time = None
                drowsy_alert_played = False

        # ------------------ YOLO DETECTION ------------------
        yolo_results = yolo_model(frame, verbose=False)

        phone_detected = False
        seatbelt_detected = False

        for box in yolo_results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # PHONE DETECTION
            if cls_id == PHONE_CLASS_ID and conf > 0.5:
                phone_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # SEATBELT DETECTION
            if cls_id == SEATBELT_CLASS_ID and conf > 0.5:
                seatbelt_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "SEATBELT ON", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # PHONE ALERT
        if phone_detected:
            phone_frame_count += 1
        else:
            phone_frame_count = 0
            phone_alert_played = False

        if phone_frame_count > 15:
            alerts.append(" Phone Usage Detected")
            phone_alert_played = True

        # SEATBELT ALERT
        if not seatbelt_detected:
            seatbelt_frame_count += 1
        else:
            seatbelt_frame_count = 0
            seatbelt_alert_played = False

        if seatbelt_frame_count > 20:
            alerts.append(" Seatbelt Not Detected")
            seatbelt_alert_played = True

        # ------------------ STREAMLIT DISPLAY ------------------
        frame_placeholder.image(frame, channels="BGR")

        if alerts:
            alert_placeholder.markdown("### Alerts:")
            for a in alerts:
                alert_placeholder.markdown(f"**{a}**")
        else:
            alert_placeholder.empty()

        # ------------------ SNAPSHOT ------------------
        if snapshot_button:
            timestamp = int(time.time())
            cv2.imwrite(f"snapshot_{timestamp}.jpg", frame)
            st.success(f"Snapshot saved as snapshot_{timestamp}.jpg")

        # BREAK if ESC pressed
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()