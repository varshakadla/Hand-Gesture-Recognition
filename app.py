import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp

# Load the saved gesture recognition model
classifier = load_model('model/keras_model.h5')

# List of gesture names
gesture_names = ["Call Me", "Fingers Crossed", "Heart", "Hello", "Love", "Namaskar", "Peace", "Power", "Rock", "Stop", "Super", "Swag", "Thumbsdown", "Thumbsup", "You"]

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

# Function to get hand landmarks
def get_hand_landmarks(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            return hand_landmarks
    return None

# Function to get the region of interest (ROI) around the hand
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

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame. Exiting...")
        break

    frame = cv2.flip(frame, 1)

    hand_landmarks = get_hand_landmarks(frame)
    roi = get_roi(frame, hand_landmarks)

    if roi is not None:
        roi_resized = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
        roi_input = np.expand_dims(roi_resized, axis=0)
        roi_input = roi_input / 255.0

        # Get gesture prediction probabilities
        prediction = classifier.predict(roi_input)

        # Interpret gesture prediction
        class_idx = np.argmax(prediction)
        gesture_result = gesture_names[class_idx]

        # landmarks and prediction result 
        if hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.putText(frame, gesture_result, (10, 30), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == 13:  
        break

# Release video capture and close all windows
cap.release()
cv2.destroyAllWindows()
