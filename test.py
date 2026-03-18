from flask import Flask, render_template, Response, redirect, url_for, jsonify, request
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
import os


app = Flask(__name__)

# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load the saved gesture recognition model
classifier = load_model('model/keras_model.h5')

# Initialize MediaPipe Hands with hand detection
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

# List of gesture names
gesture_names = ["Call Me", "Fingers Crossed", "Heart", "Hello", "Love", "Namaskar", "Peace", "Power", "Rock", "Stop", "Super", "Swag", "Thumbsdown", "Thumbsup", "You"]

mp_drawing = mp.solutions.drawing_utils

def get_hand_landmarks(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            return hand_landmarks
    return None

def get_roi(frame, hand_landmarks):
    if not hand_landmarks:
        return None
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    min_x = min(wrist.x, thumb_tip.x, pinky_tip.x) * frame.shape[1]
    min_y = min(wrist.y, thumb_tip.y, pinky_tip.y) * frame.shape[0]
    max_x = max(wrist.x, thumb_tip.x, pinky_tip.x) * frame.shape[1]
    max_y = max(wrist.y, thumb_tip.y, pinky_tip.y) * frame.shape[0]
    center_x = (min_x + max_x) // 2
    center_y = (min_y + max_y) // 2
    roi_size = max(max_x - min_x, max_y - min_y) * 1.5
    min_x = int(max(0, center_x - roi_size // 2))
    min_y = int(max(0, center_y - roi_size // 2))
    max_x = int(min(frame.shape[1], min_x + roi_size))
    max_y = int(min(frame.shape[0], min_y + roi_size))
    roi = frame[min_y:max_y, min_x:max_x]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return roi_rgb

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)

        hand_landmarks = get_hand_landmarks(frame)
        roi = get_roi(frame, hand_landmarks)

        if roi is not None:
            roi_resized = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
            roi_input = np.expand_dims(roi_resized, axis=0)
            roi_input = roi_input / 255.0

            prediction = classifier.predict(roi_input)
            class_idx = np.argmax(prediction)
            gesture_result = gesture_names[class_idx]

            if hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                cv2.putText(frame, gesture_result, (10, 30), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/start')
def start():
    return redirect(url_for('recognition'))

@app.route('/recognition')
def recognition():
    return render_template('recognition.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload_gesture', methods=['POST'])
def upload_gesture():
    if 'gesture_image' not in request.files:
        return jsonify({'message': 'No file part'}), 400
    
    file = request.files['gesture_image']
    gesture_label = request.form.get('gesture_label')

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        label_folder = os.path.join(UPLOAD_FOLDER, gesture_label)
        if not os.path.exists(label_folder):
            os.makedirs(label_folder)
        file_path = os.path.join(label_folder, filename)
        file.save(file_path)
        return jsonify({'message': 'File successfully uploaded'})

    return jsonify({'message': 'Failed to upload file'}), 500


# Function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'jpg', 'jpeg', 'png'}

@app.route('/close', methods=['POST'])
def close():
    
    return redirect(url_for('home'))

if __name__ == "__main__":
    app.run(debug=True)
