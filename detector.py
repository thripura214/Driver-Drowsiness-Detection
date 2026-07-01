import cv2
import mediapipe as mp
import pygame

from utils import calculate_ear, calculate_mar

# Initialize Alarm
pygame.mixer.init()
pygame.mixer.music.load("alarm.mp3")

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh

# Eye landmarks
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth landmarks
MOUTH = [13, 14, 78, 308]

# Thresholds
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.08
CONSECUTIVE_FRAMES = 20

COUNTER = 0

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def detect_eyes(frame):
    global COUNTER

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            h, w, _ = frame.shape

            left_eye_points = []
            right_eye_points = []
            mouth_points = []

            # LEFT EYE
            for idx in LEFT_EYE:
                point = face_landmarks.landmark[idx]

                x = int(point.x * w)
                y = int(point.y * h)

                left_eye_points.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # RIGHT EYE
            for idx in RIGHT_EYE:
                point = face_landmarks.landmark[idx]

                x = int(point.x * w)
                y = int(point.y * h)

                right_eye_points.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # MOUTH
            for idx in MOUTH:
                point = face_landmarks.landmark[idx]

                x = int(point.x * w)
                y = int(point.y * h)

                mouth_points.append((x, y))
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)

            # EAR
            left_ear = calculate_ear(left_eye_points)
            right_ear = calculate_ear(right_eye_points)

            ear = (left_ear + right_ear) / 2

            # MAR
            mar = calculate_mar(mouth_points)

            cv2.putText(
                frame,
                f"EAR: {ear:.2f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"MAR: {mar:.2f}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            # Drowsiness Logic
            if ear < EAR_THRESHOLD:
                COUNTER += 1
            else:
                COUNTER = 0

            cv2.putText(
                frame,
                f"Counter: {COUNTER}",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # Alarm
            if COUNTER >= CONSECUTIVE_FRAMES:

                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play()

                cv2.putText(
                    frame,
                    "DROWSINESS DETECTED!",
                    (50, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

            else:
                pygame.mixer.music.stop()

            # Yawn Detection
            if mar > MAR_THRESHOLD:

                cv2.putText(
                    frame,
                    "YAWNING DETECTED!",
                    (50, 230),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 255),
                    3
                )

    return frame