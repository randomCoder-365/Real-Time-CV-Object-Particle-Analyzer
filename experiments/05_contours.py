
import cv2
import numpy as np

image = cv2.imread("data/particles.png")

if image is None:
    raise FileNotFoundError("Image not found")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

_, binary = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = np.ones((3, 3), dtype=np.uint8)

cleaned = cv2.morphologyEx(
    binary, cv2.MORPH_OPEN, kernel
)

# Detect contours
contours, hierarchy = cv2.findContours(
    cleaned,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Make a copy of the original image
output = image.copy()

particle_count = 0

for contour in contours:

    area = cv2.contourArea(contour)

    # Ignore very small objects
    if area < 100:
        continue

    particle_count += 1

    # Get bounding box coordinates
    x, y, w, h = cv2.boundingRect(contour)

    # Draw contour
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

    # Display particle number
    cv2.putText(
        output,
        f"ID: {particle_count}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    print(f"Particle {particle_count}: {area:.2f} px^2")

print("Total particles:", particle_count)

cv2.imshow("Binary Mask", cleaned)
cv2.imshow("Detected Particles", output)

cv2.waitKey(0)
cv2.destroyAllWindows()
