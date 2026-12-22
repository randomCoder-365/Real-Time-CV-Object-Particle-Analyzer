
import cv2
import numpy as np

# Read the image
image = cv2.imread("data/overlapping_particles.png")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Convert to binary
_, binary = cv2.threshold(
    gray, 127, 255, cv2.THRESH_BINARY
)

# Calculate distance transform
distance = cv2.distanceTransform(
    binary, cv2.DIST_L2, 5
)

# Normalize for visualization
normalized = cv2.normalize(
    distance, None, 0, 255, cv2.NORM_MINMAX
)

normalized = normalized.astype(np.uint8)

# Apply a colour map
heatmap = cv2.applyColorMap(
    normalized, cv2.COLORMAP_JET
)

# Display results
cv2.imshow("Original Image", image)
cv2.imshow("Binary Image", binary)
cv2.imshow("Distance Transform", heatmap)

cv2.waitKey(0)
cv2.destroyAllWindows()
