# Advanced Smart Driver Monitoring System
# Includes: Drowsiness, Head Direction, Phone Usage, Hand Detection (basic), Voice Alerts

import cv2
import mediapipe as mp
import time
import pyttsx3
import threading
from ultralytics import YOLO

# ---------------- VOICE ----------------
engine = pyttsx3.init('sapi5')
engine.setProperty('rate', 150)

def speak(text):
    threading.Thread(target=_speak, args=(text,), daemon=True).start()

def _speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------------- YOLO ----------------
yolo_model = YOLO("yolov8n.pt")
PHONE_CLASS_ID = 67

# ---------------- MEDIAPIPE ----------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EYE_THRESHOLD = 8
DROWSY_TIME = 2
LOOK_AWAY_TIME = 2

eye_start = None
look_start = None

drowsy_flag = False
look_flag = False
phone_flag = False
hand_flag = False

phone_count = 0

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -------- FACE --------
    face_results = face_mesh.process(rgb)
    if face_results.multi_face_landmarks:
        face = face_results.multi_face_landmarks[0]

        nose_x = int(face.landmark[1].x * w)

        if nose_x < w * 0.4:
            looking_forward = False
        elif nose_x > w * 0.6:
            looking_forward = False
        else:
            looking_forward = True

        if not looking_forward:
            if look_start is None:
                look_start = time.time()

            if time.time() - look_start > LOOK_AWAY_TIME:
                cv2.putText(frame, "FOCUS ON ROAD!", (30,120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                if not look_flag:
                    speak("Focus on the road")
                    look_flag = True
        else:
            look_start = None
            look_flag = False

        # Drowsiness
        left_eye = [int(face.landmark[i].y * h) for i in LEFT_EYE]
        right_eye = [int(face.landmark[i].y * h) for i in RIGHT_EYE]

        eye_open = ((max(left_eye)-min(left_eye)) + (max(right_eye)-min(right_eye))) / 2

        if eye_open < EYE_THRESHOLD:
            if eye_start is None:
                eye_start = time.time()

            if time.time() - eye_start > DROWSY_TIME:
                cv2.putText(frame, "DROWSY!", (30,60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                if not drowsy_flag:
                    speak("Don't sleep")
                    drowsy_flag = True
        else:
            eye_start = None
            drowsy_flag = False

    # -------- PHONE --------
    results = yolo_model(frame, verbose=False)
    phone_detected = False

    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls == PHONE_CLASS_ID:
            phone_detected = True

    if phone_detected:
        phone_count += 1
    else:
        phone_count = 0
        phone_flag = False

    if phone_count > 15:
        cv2.putText(frame, "PHONE DETECTED", (30,160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        if not phone_flag:
            speak("Don't use phone while driving")
            phone_flag = True

    # -------- HAND DETECTION --------
    hand_results = hands.process(rgb)
    if not hand_results.multi_hand_landmarks:
        cv2.putText(frame, "HANDS NOT DETECTED", (30,200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        if not hand_flag:
            speak("Keep your hands on the steering")
            hand_flag = True
    else:
        hand_flag = False

    cv2.imshow("Driver Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
