
from ultralytics import YOLO

# Load lightweight YOLO model
model = YOLO("yolo11n.pt")

print("Starting vehicle detection and tracking...")

# COCO classes:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
vehicle_classes = [2, 3, 5, 7]

tracked_objects = {}

results = model.track(
    source="road_sample_horizontal.mp4",
    tracker="custom_bytetrack.yaml",
    classes=vehicle_classes,
    conf=0.20,
    imgsz=640,
    vid_stride=2,
    stream=True,
    save=True,
    show=False,
    project="runs/traffic",
    name="road_demo",
    exist_ok=True
)

for result in results:
    if result.boxes is None or result.boxes.id is None:
        continue

    for box in result.boxes:
        track_id = int(box.id[0])
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        object_name = model.names[class_id]

        tracked_objects[track_id] = {
            "name": object_name,
            "confidence": confidence
        }

print("\nVEHICLE TRACKING COMPLETED!")
print("--------------------------------")

for track_id, details in tracked_objects.items():
    print(
        f"ID {track_id}: {details['name']} "
        f"({details['confidence']:.2%})"
    )

print("--------------------------------")
print("Unique vehicle IDs:", len(tracked_objects))
print("Processed video: runs/traffic/road_demo/")
