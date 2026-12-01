import cv2
img = cv2. imread ('./imgs/gta6.png')
imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask1 = cv2.inRange(imgHSV, (161, 90, 100), (179, 255, 255))
mask2 = cv2.inRange(imgHSV, (0, 90, 100), (10, 255, 255))
mask = cv2.bitwise_or(mask1, mask2)

result = cv2.bitwise_and(img, img, mask=mask)

cv2.imwrite('./imgs/mask.png', mask)
cv2.imwrite('./imgs/result.png', result)

cv2.imshow('Original', img)
cv2.imshow('Masque', mask)
cv2.imshow('Resultat', result)
cv2.waitKey(0)
cv2.destroyAllWindows()
