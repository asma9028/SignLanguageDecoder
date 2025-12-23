import cv2, os
import numpy as np

data, labels, classes = [], [], []
class_names = ["call me","dislike", "father","friend","good bye","good luck","hello","help","home","i love you","lock","loser","make","more","no","okay","pray","where"]

for idx, cls in enumerate(class_names):
    classes.append(cls)
    for file in os.listdir(f"dataset/{cls}"):
        img = cv2.imread(f"dataset/{cls}/{file}")
        img = cv2.resize(img, (64, 64))
        data.append(img)
        labels.append(idx)

data = np.array(data)
labels = np.array(labels)

np.save("data.npy", data)
np.save("labels.npy", labels)
np.save("classes.npy", classes)

print("✅ Dataset saved as data.npy, labels.npy, classes.npy")