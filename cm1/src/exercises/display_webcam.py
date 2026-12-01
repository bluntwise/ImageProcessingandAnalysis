import cv2 

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cap.set(cv2.CAP_PROP_BRIGHTNESS, 180)

cap.set(cv2.CAP_PROP_CONTRAST, 50)

succes, img = cap.read()

while succes:
    cv2.imshow("Webcam", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    succes, img = cap.read()

cap.release()
cv2.destroyAllWindows()