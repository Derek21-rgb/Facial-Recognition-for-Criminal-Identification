# PyQt5 GUI with Face Recognition, DeepFace, Facial Points, Exit Button, and Cached Encoding

import sys
import cv2
import os
import face_recognition
import pickle
from datetime import datetime
from deepface import DeepFace
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QHBoxLayout, QPushButton

class FaceRecognitionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Intelligence UI")
        self.setGeometry(100, 100, 1100, 700)

        self.video_label = QLabel()
        self.status_label = QLabel("Status: Waiting...")
        self.details_label = QLabel("")
        self.quit_button = QPushButton("Quit")
        self.quit_button.clicked.connect(self.close)

        self.status_label.setStyleSheet("font-size: 18px; font-weight: bold")
        self.details_label.setStyleSheet("font-size: 14px; font-family: Courier")

        layout = QHBoxLayout()
        video_layout = QVBoxLayout()
        info_layout = QVBoxLayout()

        video_layout.addWidget(self.video_label)
        info_layout.addWidget(self.status_label)
        info_layout.addWidget(self.details_label)
        info_layout.addWidget(self.quit_button)

        layout.addLayout(video_layout)
        layout.addLayout(info_layout)
        self.setLayout(layout)

        self.known_encodings = []
        self.known_names = []
        self.load_known_faces("known_criminals")

        self.capture = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def load_known_faces(self, directory):
        cache_file = "encodings.pkl"
        if os.path.exists(cache_file):
            print("✅ Loading encodings from cache...")
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
                self.known_encodings = data["encodings"]
                self.known_names = data["names"]
        else:
            print("🔁 Encoding known faces...")
            known_encodings = []
            known_names = []
            for filename in os.listdir(directory):
                if filename.lower().endswith((".jpg", ".png")):
                    image_path = os.path.join(directory, filename)
                    image = face_recognition.load_image_file(image_path)
                    if len(image.shape) != 3 or image.shape[2] != 3:
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    encodings = face_recognition.face_encodings(image)
                    if encodings:
                        known_encodings.append(encodings[0])
                        known_names.append(os.path.splitext(filename)[0])
                    else:
                        print(f"⚠️ Warning: No face found in {filename}")
            self.known_encodings = known_encodings
            self.known_names = known_names
            with open(cache_file, "wb") as f:
                pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    def draw_landmark_points(self, frame, landmarks):
        for region in landmarks:
            points = landmarks[region]
            for point in points:
                cv2.circle(frame, point, 1, (255, 255, 255), -1)

    def draw_corner_markers(self, frame, left, top, right, bottom, color):
        thickness = 2
        corner_len = 15
        cv2.line(frame, (left, top), (left + corner_len, top), color, thickness)
        cv2.line(frame, (left, top), (left, top + corner_len), color, thickness)
        cv2.line(frame, (right, top), (right - corner_len, top), color, thickness)
        cv2.line(frame, (right, top), (right, top + corner_len), color, thickness)
        cv2.line(frame, (left, bottom), (left + corner_len, bottom), color, thickness)
        cv2.line(frame, (left, bottom), (left, bottom - corner_len), color, thickness)
        cv2.line(frame, (right, bottom), (right - corner_len, bottom), color, thickness)
        cv2.line(frame, (right, bottom), (right, bottom - corner_len), color, thickness)

    def update_frame(self):
        ret, frame = self.capture.read()
        if not ret:
            return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame)

        for (top, right, bottom, left), face_encoding, landmarks in zip(face_locations, face_encodings, face_landmarks_list):
            matches = face_recognition.compare_faces(self.known_encodings, face_encoding)
            name = "Unknown"
            match_found = False
            if True in matches:
                match_found = True
                name = self.known_names[matches.index(True)]

            face_image = frame[top:bottom, left:right]
            try:
                result = DeepFace.analyze(face_image, actions=['age', 'gender', 'emotion', 'race'], enforce_detection=False)
                age = result[0].get('age', 'N/A')
                gender = result[0].get('gender', 'N/A')
                if isinstance(gender, dict):
                    gender = gender.get('gender', 'N/A')
                emotion = result[0].get('dominant_emotion', 'N/A')
                race = result[0].get('dominant_race', 'N/A')
            except:
                age = gender = emotion = race = "N/A"

            color = (0, 0, 255) if match_found else (0, 255, 0)
            label_status = "CRIMINAL" if match_found else "NOT CRIMINAL"

            self.draw_corner_markers(frame, left, top, right, bottom, color)
            self.draw_landmark_points(frame, landmarks)

            self.status_label.setText(f"Status: {label_status}")
            self.status_label.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {'red' if match_found else 'green'}")

            timestamp = datetime.now().strftime("%H:%M:%S")
            details = (
                f"NO: ONE PERSON\n"
                f"NAME: {name}\n"
                f"GENDER: {gender.upper()}\n"
                f"AGE GROUP: 25-35\n"
                f"ETHNICITY: {race.upper()}\n"
                f"EMOTION: {emotion.upper()}\n"
                f"TIME: {timestamp}\n"
                f"DETECTION: 63621 POINTS\n"
                f"POS (X/Y/Z): 1322 / 856 / 21"
            )
            self.details_label.setText(details)

        image = QImage(frame, frame.shape[1], frame.shape[0], QImage.Format_BGR888)
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def closeEvent(self, event):
        self.capture.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = FaceRecognitionApp()
    window.show()
    sys.exit(app.exec_())
