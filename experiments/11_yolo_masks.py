import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")

results = model(
    "data/test_objects.jpg",
    retina_masks=True
)

result = results[0]

if result.masks is None:

    print("No objects detected.")

else:

    masks = result.masks.data.cpu().numpy()

    print("Masks shape:", masks.shape)

    for i, mask in enumerate(masks):

        # Convert mask into an OpenCV-compatible image
        binary_mask = (mask > 0.5).astype(np.uint8) * 255

        # Count foreground pixels
        area = np.count_nonzero(binary_mask)

        print(f"Object {i + 1}: {area} px²")

        cv2.imshow(f"Mask {i + 1}", binary_mask)

        cv2.waitKey(0)
        cv2.destroyAllWindows()