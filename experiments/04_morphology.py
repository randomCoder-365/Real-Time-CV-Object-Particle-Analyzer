
import cv2
import numpy as np

image = cv2.imread("data/particles.png")

if image is None:
    raise FileNotFoundError("Image not found")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Add small white noise pixels
rng = np.random.default_rng(42)

for i in range(500):
    x = rng.integers(0, binary.shape[1])
    y = rng.integers(0, binary.shape[0])

    binary[y, x] = 255

# Create a 3 x 3 structuring element
kernel = np.ones((3, 3), dtype=np.uint8)

# Apply morphological operations
eroded = cv2.erode(binary, kernel, iterations=1)

dilated = cv2.dilate(binary, kernel, iterations=1)

opened = cv2.morphologyEx(
    binary, cv2.MORPH_OPEN, kernel
)

closed = cv2.morphologyEx(
    binary, cv2.MORPH_CLOSE, kernel
)

cv2.imshow("Noisy Binary Image", binary)
cv2.imshow("Erosion", eroded)
cv2.imshow("Dilation", dilated)
cv2.imshow("Opening", opened)
cv2.imshow("Closing", closed)

cv2.waitKey(0)
cv2.destroyAllWindows()
