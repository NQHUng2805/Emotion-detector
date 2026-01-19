"""
Real-time Emotion Detection from Webcam
Loads trained model and detects emotions using MediaPipe face detection
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os
from datetime import datetime

# Configuration
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
IMG_SIZE = 48

# Emotion colors (BGR format for OpenCV)
EMOTION_COLORS = {
    'Angry': (0, 0, 255),      # Red
    'Disgust': (0, 255, 0),    # Green
    'Fear': (255, 0, 0),       # Blue
    'Happy': (0, 255, 255),    # Yellow
    'Sad': (255, 0, 255),      # Magenta
    'Surprise': (255, 255, 0), # Cyan
    'Neutral': (200, 200, 200) # Gray
}

def load_model(model_path='best_model.keras'):
    """Load trained emotion detection model"""
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found at: {model_path}")
        print(f"Please place your trained model as '{model_path}' in the same directory")
        print(f"Or specify the correct path in the load_model() function")
        return None
    
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None

def detect_emotion(frame, model, face_detector):
    """Detect emotion from frame using MediaPipe face detection"""
    
    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    results = face_detector.process(rgb_frame)
    
    if results.detections:
        h, w, _ = frame.shape
        
        for detection in results.detections:
            # Get bounding box
            bbox = detection.location_data.bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)
            
            # Ensure coordinates are within frame
            x = max(0, x)
            y = max(0, y)
            width = min(width, w - x)
            height = min(height, h - y)
            
            if width > 0 and height > 0:
                # Extract face region
                face = frame[y:y+height, x:x+width]
                
                # Convert to grayscale
                gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                
                # Resize to 48x48
                resized_face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE))
                
                # Normalize (0-1)
                normalized_face = resized_face.astype('float32') / 255.0
                
                # Reshape for model (1, 48, 48, 1)
                input_data = np.expand_dims(np.expand_dims(normalized_face, axis=0), axis=-1)
                
                # Predict emotion
                prediction = model.predict(input_data, verbose=0)
                emotion_idx = np.argmax(prediction[0])
                emotion = EMOTION_LABELS[emotion_idx]
                confidence = prediction[0][emotion_idx]
                
                # Draw bounding box
                color = EMOTION_COLORS.get(emotion, (200, 200, 200))
                cv2.rectangle(frame, (x, y), (x+width, y+height), color, 2)
                
                # Draw emotion label and confidence
                label = f"{emotion} ({confidence:.2f})"
                cv2.putText(frame, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    return frame

def main():
    """Main function for webcam emotion detection"""
    
    print("="*60)
    print("Real-time Emotion Detection from Webcam")
    print("="*60)
    print("\nLoading model...")
    
    # Load model - specify the path to your model file
    # Options:
    # 1. Place best_model.keras in same directory as this script
    # 2. Or specify full path: load_model('path/to/your/model.keras')
    model = load_model('best_model.keras')
    if model is None:
        return
    
    # Initialize MediaPipe Face Detection
    mp_face_detection = mp.solutions.face_detection
    face_detector = mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.5
    )
    
    print("✅ Model and face detector initialized")
    print("\nStarting webcam...")
    print("Press 'q' to quit\n")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("ERROR: Failed to read frame from webcam!")
            break
        
        # Mirror the frame
        frame = cv2.flip(frame, 1)
        
        # Detect emotion
        frame = detect_emotion(frame, model, face_detector)
        
        # Add FPS counter
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processing frame {frame_count}...")
        
        # Display frame
        cv2.imshow('Emotion Detection', frame)
        
        # Check for quit
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    face_detector.close()
    
    print("\n" + "="*60)
    print("Webcam closed. Goodbye!")
    print("="*60)

if __name__ == '__main__':
    main()
