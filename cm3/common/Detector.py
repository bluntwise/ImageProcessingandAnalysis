import cv2
import numpy as np


class ColorDetector:
    def __init__(self):
        self.colors = {
            "Red_1": ([0, 90, 100], [10, 255, 255]),
            "Yellow": ([11, 90, 100], [35, 255, 255]),
            "Green": ([36, 90, 100], [70, 255, 255]),
            "Cyan": ([71, 90, 100], [100, 255, 255]),
            "Blue": ([101, 90, 100], [120, 255, 255]),
            "Violet": ([121, 90, 100], [130, 255, 255]),
            "Magenta": ([131, 90, 100], [159, 255, 255]),
            "Pink": ([161, 90, 100], [166, 255, 255]),
            "Red_2": ([167, 90, 100], [180, 255, 255]),
        }

    def get_color_label(self, hsv, mask):
        color_label = "Unknown"
        masked_hsv = cv2.bitwise_and(hsv, hsv, mask=mask)
        mean = cv2.mean(masked_hsv, mask=mask)[:3]
        for label, (lower, upper) in self.colors.items():
            if np.all(np.greater_equal(mean, lower)) and np.all(np.less_equal(mean, upper)):
                color_label = label
        return color_label, mean

    def detect(self, image, hsv):
        results = []
        contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.drawContours(mask, [contour], -1, (255), cv2.FILLED)
            color_label, mean = self.get_color_label(hsv, mask)
            results.append((contour, color_label, mean))
        return results
