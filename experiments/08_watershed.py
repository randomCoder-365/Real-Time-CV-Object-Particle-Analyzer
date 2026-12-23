
import cv2
import numpy as np

# 1. Read and preprocess the image
image = cv2.imread("data/overlapping_particles.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 2. Remove small noise
kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    binary, cv2.MORPH_OPEN, kernel, iterations=2
)

# 3. Identify the expanded foreground region
sure_bg = cv2.dilate(
    opening, kernel, iterations=3
)

# 4. Calculate distance transform
distance = cv2.distanceTransform(
    opening, cv2.DIST_L2, 5
)

# 5. Identify particle centres
_, sure_fg = cv2.threshold(
    distance,
    0.7 * distance.max(),
    255,
    cv2.THRESH_BINARY
)

sure_fg = np.uint8(sure_fg)

# 6. Identify unknown regions
unknown = cv2.subtract(sure_bg, sure_fg)

# 7. Create markers
_, markers = cv2.connectedComponents(sure_fg)

markers = markers + 1
markers[unknown == 255] = 0

# 8. Apply watershed
markers = cv2.watershed(image.copy(), markers)

# 9. Draw the separating boundaries
result = image.copy()
result[markers == -1] = [0, 0, 255]

# 10. Count particles
particle_labels = np.unique(markers)
particle_labels = particle_labels[particle_labels > 1]

print("Total particles:", len(particle_labels))

# 11. Display intermediate results
cv2.imshow("Original", image)
cv2.imshow("Sure Foreground", sure_fg)
cv2.imshow("Expanded Foreground", sure_bg)
cv2.imshow("Unknown Region", unknown)
cv2.imshow("Watershed Result", result)

cv2.waitKey(0)
cv2.destroyAllWindows()
