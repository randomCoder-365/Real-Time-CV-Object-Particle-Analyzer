from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")

results = model("data/test_objects.jpg")
result = results[0]

print("Original image shape:", result.orig_shape)
print("Number of objects:", len(result.boxes))

for i, box in enumerate(result.boxes):

    class_id = int(box.cls.item())
    class_name = result.names[class_id]

    confidence = box.conf.item()

    coordinates = box.xyxy[0].tolist()

    print(f"\nObject {i + 1}")
    print("Class:", class_name)
    print("Confidence:", confidence)
    print("Bounding box:", coordinates)