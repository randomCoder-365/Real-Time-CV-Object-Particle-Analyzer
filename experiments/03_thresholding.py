
import cv2

image = cv2.imread("data/particles.png")

if image is None:
    raise FileNotFoundError("Image not found")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Manual thresholding
ret_manual, binary_manual = cv2.threshold(
    blurred,
    127,
    255,
    cv2.THRESH_BINARY_INV
)

# Automatic Otsu thresholding
ret_otsu, binary_otsu = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

print("Manual threshold:", ret_manual)
print("Otsu threshold:", ret_otsu)

cv2.imshow("Grayscale", gray)
cv2.imshow("Manual Threshold", binary_manual)
cv2.imshow("Otsu Threshold", binary_otsu)

cv2.waitKey(0)
cv2.destroyAllWindows()
