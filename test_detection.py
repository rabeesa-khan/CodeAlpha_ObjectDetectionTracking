
from ultralytics import YOLO

# Load the lightweight YOLO model
model = YOLO("yolo11n.pt")

# Run detection on a sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    conf=0.25
)

print("\nOBJECT DETECTION SUCCESSFUL!")

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        object_name = model.names[class_id]

        print(f"{object_name}: {confidence:.2%}")