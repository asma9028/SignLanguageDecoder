import cv2
import os

# Create folders
for label in ["call me","dislike","done","father","friend", "good bye","good luck","hello","help","home","i love you","lock","loser","make","more","no","okay","pray","super","where"]:
    os.makedirs(f"dataset/{label}", exist_ok=True)

cap = cv2.VideoCapture(0)
current_label = "okay"   # <-- change to "hello" when collecting hello samples
count = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    x, y, w, h = 100, 100, 300, 300
    roi = frame[y:y+h, x:x+w]
    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Collecting", frame)

    # Save every key press as sample
    key = cv2.waitKey(1)
    if key == ord("s"):  
        cv2.imwrite(f"dataset/{current_label}/{count}.jpg", roi)
        count += 1
        print(f"Saved {count} images for {current_label}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
