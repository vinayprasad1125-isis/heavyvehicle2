
import cv2
from ultralytics import YOLO

# Load a larger pretrained model
model = YOLO("yolo26s.pt")

# Only these categories are allowed
ALLOWED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
}

# Convert allowed category names into model class IDs
allowed_ids = [
    class_id
    for class_id, name in model.names.items()
    if name in ALLOWED_CLASSES
]

print("Allowed classes:", [model.names[i] for i in allowed_ids])

# Open the MacBook camera
camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    raise SystemExit("ERROR: Could not open camera.")

print("Live vehicle detection started!")
print("Press Q in the camera window to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Detect only allowed classes
        results = model.predict(
            source=frame,
            imgsz=960,
            conf=0.25,
            classes=allowed_ids,
            verbose=False
        )

        result = results[0]
        annotated_frame = result.plot()

        detected = set()

        # Print detected classes for debugging
        for box in result.boxes:
            label = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])

            detected.add(label)
            print(f"\rDetected: {label} ({confidence:.2f})", end="")

        if detected:
            message = "Detected: " + ", ".join(sorted(detected))
            color = (0, 255, 0)
        else:
            message = "No target detected"
            color = (0, 0, 255)

        cv2.putText(
            annotated_frame,
            message,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        cv2.imshow(
            "Blind Spot AI - Vehicle Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("\nCamera closed.")
