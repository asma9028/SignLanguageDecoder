import cv2
import os
gesture = "father"  
folder = os.path.join("dataset", gesture)
os.makedirs(folder, exist_ok=True)
count = len(os.listdir(folder))

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame,1)
    cv2.putText(frame, f"{gesture} | {count} images", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Capture Gesture", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):  # press 'c' to capture
        cv2.imwrite(os.path.join(folder, f"{gesture}_{count}.jpg"), frame)
        count += 1
        print(f"Saved image {count}")
    elif key == ord('q'):  # press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()