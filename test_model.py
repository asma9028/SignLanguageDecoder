import numpy as np
from tensorflow.keras.models import load_model

# Load data and labels
data = np.load("data.npy")
labels = np.load("labels.npy")
classes = np.load("classes.npy", allow_pickle=True).tolist()

# Load your trained model
model = load_model("sign_model.h5")

# Pick first 5 samples to test
for i in range(5):
    img = data[i]
    img = np.expand_dims(img, axis=0)  # add batch dimension
    pred = model.predict(img, verbose=0)
    print(f"Sample {i}")
    print("  True label:", labels[i], f"({classes[labels[i]]})")
    print("  Predicted:", np.argmax(pred), f"({classes[np.argmax(pred)]})")
    print("  Probabilities:", pred)
    print()