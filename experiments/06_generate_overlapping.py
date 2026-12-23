
import cv2
import numpy as np
from pathlib import Path

# Create a black image
image = np.zeros((400, 600, 3), dtype=np.uint8)

# Each tuple contains (centre_x, centre_y, radius)
particles = [
    (100, 100, 45),
    (180, 100, 45),
    (350, 100, 45),
    (100, 280, 45),
    (350, 280, 45),
    (430, 280, 45)
]

# Draw the particles
for x, y, radius in particles:
    cv2.circle(image, (x, y), radius, (255, 255, 255), -1)

# Save the image
Path("data").mkdir(exist_ok=True)
cv2.imwrite("data/overlapping_particles.png", image)

cv2.imshow("Overlapping Particles", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
