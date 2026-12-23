import cv2
import numpy as np
from ultralytics import YOLO


def analyze_particles(
    image_path,
    model_path="yolov8n-seg.pt",
    confidence=0.25
):

    # Load YOLO segmentation model
    model = YOLO(model_path)

    # Run inference
    results = model(
        image_path,
        conf=confidence,
        retina_masks=True
    )

    result = results[0]

    # Store measurements of detected objects
    particle_data = []

    # Create annotated output image
    annotated_image = result.plot()

    # Handle images with no detections
    if result.masks is None:
        return annotated_image, particle_data

    # Convert mask tensors into NumPy arrays
    masks = result.masks.data.cpu().numpy()

    for i, mask in enumerate(masks):

        binary_mask = (
            (mask > 0.5).astype(np.uint8) * 255
        )

        # 1. Projected area
        area = int(np.count_nonzero(binary_mask))

        if area == 0:
            continue

        # 2. Equivalent circular diameter
        equivalent_diameter = np.sqrt(
            4 * area / np.pi
        )

        # Extract mask contours
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        # Combine contour points
        points = np.concatenate(contours)

        # Fit minimum-area rotated rectangle
        rect = cv2.minAreaRect(points)

        width, height = rect[1]

        # 3. Aspect ratio
        if min(width, height) > 0:
            aspect_ratio = (
                max(width, height) /
                min(width, height)
            )
        else:
            aspect_ratio = None

        # Extract model confidence
        score = result.boxes.conf[i].item()

        # Extract predicted class
        class_id = int(
            result.boxes.cls[i].item()
        )

        class_name = result.names[class_id]

        # Store measurements
        particle_data.append({
            "id": i + 1,
            "class": class_name,
            "confidence": round(score, 3),
            "area_px2": area,
            "diameter_px": round(
                float(equivalent_diameter), 2
            ),
            "aspect_ratio": (
                round(aspect_ratio, 2)
                if aspect_ratio is not None
                else None
            )
        })

    return annotated_image, particle_data


if __name__ == "__main__":

    output_image, measurements = analyze_particles(
        "data/overlapping_particles.jpg"
    )

    print("Total measured objects:", len(measurements))

    for particle in measurements:
        print(particle)

    cv2.imshow("YOLO Analysis", output_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()