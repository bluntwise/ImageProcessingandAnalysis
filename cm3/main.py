import cv2
from common.Detector import ColorDetector

IMAGE = './imgs/shapes_002.jpg'

img = cv2.imread(IMAGE)
imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask1 = cv2.inRange(imgHSV, (161, 90, 100), (179, 255, 255))
mask2 = cv2.inRange(imgHSV, (0, 90, 100), (10, 255, 255))
mask = cv2.bitwise_or(mask1, mask2)

result = cv2.bitwise_and(img, img, mask=mask)

detector = ColorDetector()
colors_mask = cv2.inRange(imgHSV, (0, 90, 100), (179, 255, 255))
contours_img = img.copy()
for contour, label, mean in detector.detect(colors_mask, imgHSV):
    if cv2.contourArea(contour) < 100:
        continue
    cv2.drawContours(contours_img, [contour], -1, (0, 255, 0), 2)
    x, y, w, h = cv2.boundingRect(contour)
    cv2.putText(contours_img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    print(label, [round(v) for v in mean])

cv2.imwrite('./imgs/mask.png', mask)
cv2.imwrite('./imgs/result.png', result)
cv2.imwrite('./imgs/shapes_002.jpg', contours_img)

cv2.imshow('Original', img)
cv2.imshow('Masque', mask)
cv2.imshow('Resultat', result)
cv2.imshow('Contours', contours_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
