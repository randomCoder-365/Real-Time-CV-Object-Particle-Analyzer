
import cv2
import numpy as np
import math
import csv
from pathlib import Path


def analyze_watershed(
    image,
    min_area=100,
    distance_threshold=0.7,
    dark_particles=False
):

    if image is None:
        raise ValueError("Invalid input image")

    if not 0 < distance_threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")

    # -----------------------------
    # 1. Image preprocessing
    # -----------------------------

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    threshold_type = (
        cv2.THRESH_BINARY_INV
        if dark_particles
        else cv2.THRESH_BINARY
    )

    _, binary = cv2.threshold(
        gray, 0, 255,
        threshold_type + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)

    opening = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        kernel, iterations=2
    )

    # -----------------------------
    # 2. Watershed segmentation
    # -----------------------------

    sure_bg = cv2.dilate(
        opening, kernel, iterations=3
    )

    distance = cv2.distanceTransform(
        opening, cv2.DIST_L2, 5
    )

    _, sure_fg = cv2.threshold(
        distance,
        distance_threshold * distance.max(),
        255,
        cv2.THRESH_BINARY
    )

    sure_fg = np.uint8(sure_fg)

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(
        image.copy(), markers
    )

    # -----------------------------
    # 3. Particle measurements
    # -----------------------------

    annotated = image.copy()
    particles = []

    for label in np.unique(markers):

        # Ignore background and boundaries
        if label <= 1:
            continue

        # Extract individual particle mask
        mask = np.uint8(
            (markers == label) & (binary > 0)
        ) * 255

        # Calculate area
        area = int(cv2.countNonZero(mask))

        # Ignore very small particles
        if area < min_area:
            continue

        # Calculate equivalent diameter
        diameter = math.sqrt(4 * area / math.pi)

        # Find the particle boundary
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)

        # Find rotated bounding rectangle
        rect = cv2.minAreaRect(contour)

        width, height = rect[1]

        if min(width, height) > 0:
            aspect_ratio = max(width, height) / min(width, height)
        else:
            aspect_ratio = None

        # Assign particle ID
        particle_id = len(particles) + 1

        # Store measurements
        particles.append({
            "id": particle_id,
            "area_px2": area,
            "equivalent_diameter_px": round(diameter, 2),
            "width_px": round(width, 2),
            "height_px": round(height, 2),
            "aspect_ratio": (
                round(aspect_ratio, 3)
                if aspect_ratio is not None
                else None
            )
        })

        # Draw particle boundary
        cv2.drawContours(
            annotated, [contour], -1,
            (0, 255, 0), 2
        )

        # Find particle centre
        moments = cv2.moments(mask, binaryImage=True)

        if moments["m00"] != 0:

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            cv2.putText(
                annotated,
                str(particle_id),
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    return annotated, particles, markers


# -----------------------------
# 4. Test the analyzer
# -----------------------------

if __name__ == "__main__":

    image = cv2.imread(
        "data/overlapping_particles.png"
    )

    result, particles, markers = analyze_watershed(image)

    print("Total particles:", len(particles))

    for particle in particles:
        print(particle)

    # Create output directory
    Path("outputs").mkdir(exist_ok=True)

    # Save annotated image
    cv2.imwrite(
        "outputs/watershed_result.png",
        result
    )

    # Save measurements as CSV
    if particles:

        with open(
            "outputs/watershed_measurements.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=particles[0].keys()
            )

            writer.writeheader()
            writer.writerows(particles)

    cv2.imshow("Watershed Analysis", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
