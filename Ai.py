import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
import time


try:
    model = load_model('sign01.h5')
except Exception as e:
    print(f"Error: Could not load the model file. Make sure 'sign_language_model.h5' is in the same directory.")
    print(f"Details: {e}")
    exit()


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])


labels = ['b','a']

num_model_classes = model.output_shape[1]
if num_model_classes != len(labels):
    print(f"Error: The model was trained on {num_model_classes} classes, but your labels list has {len(labels)} items.")
    print("Please make sure your 'labels' list matches the number of classes in your model.")
    exit()


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream. Make sure your webcam is connected.")
    exit()

while True:
    
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to read frame from webcam.")
        break

 
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


    results = hands.process(rgb_frame)
    
    predicted_label = "Looking for a hand..."

    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
          
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            

            h, w, c = frame.shape
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                if x < x_min: x_min = x
                if y < y_min: y_min = y
                if x > x_max: x_max = x
                if y > y_max: y_max = y

            padding = 20
            x1 = max(0, x_min - padding)
            y1 = max(0, y_min - padding)
            x2 = min(w, x_max + padding)
            y2 = min(h, y_max + padding)

          
            hand_roi = frame[y1:y2, x1:x2]

   
            if hand_roi.size > 0:
             
                gray_hand = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                resized_hand = cv2.resize(gray_hand, (28, 28))

            
                input_data = np.reshape(resized_hand, (1, 28, 28, 1))
                input_data = input_data / 255.0

    
                prediction = model.predict(input_data, verbose=0)
                
            
                predicted_class = np.argmax(prediction)
                
             
                predicted_label = labels[predicted_class]
    

    text = f"Predicted: {predicted_label}"
    cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

  
    cv2.imshow('Sign Language Recognizer', frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
