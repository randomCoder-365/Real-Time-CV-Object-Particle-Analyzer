
import cv2
import numpy as np
from pathlib import Path

# Create a white image of 600 x 800 pixels
image = np.full((600, 800, 3), 255, dtype=np.uint8)

# Draw three circular particles
cv2.circle(image, (150, 150), 50, (40, 40, 40), -1)
cv2.circle(image, (400, 150), 70, (60, 60, 60), -1)
cv2.circle(image, (650, 150), 35, (80, 80, 80), -1)

# Draw an elliptical particle
cv2.ellipse(
    image, (200, 420), (80, 45),
    30, 0, 360, (50, 50, 50), -1
)

# Draw an irregular particle
points = np.array([
    [450, 350],
    [530, 320],
    [600, 380],
    [570, 460],
    [470, 470]
], dtype=np.int32)

cv2.fillPoly(image, [points], (70, 70, 70))

# Save the image
Path("data").mkdir(exist_ok=True)
cv2.imwrite("data/particles.png", image)

cv2.imshow("Sample Particles", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
