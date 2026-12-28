
import cv2

image = cv2.imread("data/particles.png")

if image is None:
    raise FileNotFoundError("Image not found")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

print("Original shape:", image.shape)
print("Grayscale shape:", gray.shape)
print("Blurred shape:", blurred.shape)

# Display each processing stage
cv2.imshow("Original", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Blurred", blurred)

cv2.waitKey(0)
cv2.destroyAllWindows()
