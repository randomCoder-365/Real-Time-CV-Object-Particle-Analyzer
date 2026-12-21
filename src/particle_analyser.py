
import cv2
import numpy as np
from pathlib import Path


def analyze_particles(image, min_area=100):

    if image is None:
        raise ValueError("Invalid input image")

    # Step 1: Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Segmentation
    threshold, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Step 4: Morphological cleaning
    kernel = np.ones((3, 3), dtype=np.uint8)

    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    # Step 5: Contour detection
    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Step 6: Prepare output
    output = image.copy()
    particles = []

    # Step 7: Analyze each particle
    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        particle_id = len(particles) + 1

        # Store particle information
        particle = {
            "id": particle_id,
            "area_px2": round(area, 2),
            "width_px": w,
            "height_px": h
        }

        particles.append(particle)

        # Draw particle boundary
        cv2.drawContours(
            output, [contour], -1, (0, 255, 0), 2
        )

        # Draw bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + w - 1, y + h - 1),
            (255, 0, 0),
            2
        )

        # Display particle ID and area
        label = f"#{particle_id}: {area:.0f} px2"

        cv2.putText(
            output,
            label,
            (x, max(y - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

    # Step 8: Return analysis results
    return output, particles, cleaned


if __name__ == "__main__":

    image = cv2.imread("data/particles.png")

    output, particles, mask = analyze_particles(image)

    print("PARTICLE ANALYSIS REPORT")
    print("-" * 40)

    for particle in particles:
        print(particle)

    print("-" * 40)
    print("Total particles:", len(particles))

    # Save the results
    Path("outputs").mkdir(exist_ok=True)

    cv2.imwrite("outputs/detected_particles.png", output)
    cv2.imwrite("outputs/binary_mask.png", mask)

    # Display the results
    cv2.imshow("Detected Particles", output)
    cv2.imshow("Binary Mask", mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
