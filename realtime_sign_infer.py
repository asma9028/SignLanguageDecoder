import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

# Load model and classes
model = load_model("sign_model.h5")
classes = np.load("classes.npy", allow_pickle=True).tolist()

# Prediction history (last 15 frames)
history = deque(maxlen=15)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    x, y, w, h = 100, 100, 300, 300
    roi = frame[y:y+h, x:x+w]
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Preprocess ROI
    img = cv2.resize(roi, (64, 64))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    pred = model.predict(img, verbose=0)
    label_idx = np.argmax(pred)
    history.append(label_idx)

    # Majority vote smoothing
    if len(history) == history.maxlen:
        final_pred = max(set(history), key=history.count)
        text = classes[final_pred]
    else:
        text = classes[label_idx]

    cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Real-Time Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()