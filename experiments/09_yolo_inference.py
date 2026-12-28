import cv2
from ultralytics import YOLO

# Load the pretrained segmentation model
model = YOLO("yolov8n-seg.pt")

# Run inference
results = model("data/test_objects.jpg")

# Obtain the result for the first image
result = results[0]

# Draw predictions on the image
annotated_image = result.plot()

# Display the image
cv2.imshow("YOLO Segmentation", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()