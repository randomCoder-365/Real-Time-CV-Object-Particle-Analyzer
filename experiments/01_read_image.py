
import cv2

# Read the image
image = cv2.imread("data/particles.png")

# Check whether the image was loaded
if image is None:
    raise FileNotFoundError("Image could not be loaded")

# Print image information
print("Data type:", type(image))
print("Image shape:", image.shape)
print("Pixel data type:", image.dtype)

# Access an individual pixel
print("Background pixel:", image[0, 0])
print("Particle pixel:", image[150, 150])

# Display the image
cv2.imshow("Original Image", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
