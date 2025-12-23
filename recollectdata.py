import cv2, os

gesture_name = ""   # change per gesture
save_dir = f"dataset/{gesture_name}"
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Collecting - " + gesture_name, frame)

    # save frame every loop
    file_path = os.path.join(save_dir, f"{gesture_name}_{count}.jpg")
    cv2.imwrite(file_path, frame)
    count += 1

    if count >= 300:   # collect 300 images
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Collected {count} images for {gesture_name}")