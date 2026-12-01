import cv2

print("OpenCV version:", cv2.__version__)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Camera 0 failed. Trying camera 1...")
    camera.release()
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("ERROR: No camera could be opened.")
else:
    print("Camera opened successfully!")

    while True:
        ok, frame = camera.read()

        if not ok:
            print("Camera opened, but no frame received.")
            break

        cv2.imshow("MacBook Live Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
