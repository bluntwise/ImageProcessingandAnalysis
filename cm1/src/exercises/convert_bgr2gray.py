from pathlib import Path

import cv2

IMG_DIR = Path(__file__).resolve().parent.parent.parent / "img"

def convert_bgr2gray(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray
    
def load_image_gray(file_name):
    gray = cv2.imread(file_name, cv2.IMREAD_GRAYSCALE)
    return gray

def split_image(image):
    ch1, ch2, ch3 = cv2.split(image)
    return ch1, ch2, ch3

def convert_gray2bgr(image):
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return bgr

def main():
    img_color = cv2.imread(str(IMG_DIR / "william.jpg"))

    img_gray = convert_bgr2gray(img_color)
    cv2.imshow("Grayscale Image", img_gray)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Image converted to grayscale")
    print(img_color.shape)
    print(img_gray.shape)


if __name__ == "__main__":
    main()