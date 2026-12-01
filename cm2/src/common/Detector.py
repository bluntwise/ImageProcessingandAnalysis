import cv2
import numpy as np


class ShapeDetector:
    def __init__(self):
        # Précision de l'approximation : 2 % du périmètre
        self.epsilon = 0.02
        # Nom de la forme -> nombre de sommets
        self.shapes = {"Triangle": 3, "Square": 4, "Pentagon": 5,
                       "Hexagon": 6, "Circle": 8}

    def pre_processing(self, image, show=False):
        """Prépare l'image pour findContours : gris, flou, Canny, dilatation.

        Absente du poly : écrite pour que shape_detection fonctionne.
        Si show vaut True, affiche les étapes intermédiaires.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1)
        canny = cv2.Canny(blur, 50, 150)
        # La dilatation referme les petits trous dans les contours
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(canny, kernel, iterations=1)
        if show:
            cv2.imshow("Gray", gray)
            cv2.imshow("Blur", blur)
            cv2.imshow("Canny", canny)
            cv2.imshow("Dilated", dilated)
        return dilated

    def get_shape(self, vertices, ratio=1.0):
        shape = "Other"
        for label, vrt in self.shapes.items():
            if vertices == vrt:
                if vrt == 4:
                    # 4 sommets : carré si largeur ≈ hauteur, sinon rectangle
                    if 0.95 < ratio < 1.05:
                        shape = "Square"
                    else:
                        shape = "Rectangle"
                else:
                    shape = label
        return shape

    def detect(self, contour):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, self.epsilon * perimeter, True)
        x, y, w, h = cv2.boundingRect(approximation)
        vertices = len(approximation)
        shape = self.get_shape(vertices, float(w) / float(h))
        return shape, area, perimeter, vertices

    def get_bounding_rect(self, contour):
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, self.epsilon * perimeter, True)
        x, y, w, h = cv2.boundingRect(approximation)
        return x, y, w, h

    def get_center(self, contour):
        M = cv2.moments(contour)
        if M["m00"] == 0:
            # Contour sans surface : on prend le premier point
            return tuple(contour[0][0])
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return cx, cy
