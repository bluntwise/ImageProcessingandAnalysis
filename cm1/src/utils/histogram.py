import cv2
import numpy as np
import matplotlib.pyplot as plt


def make_test_image():
    """Image 400x400 en niveaux de gris, découpée en zones de valeurs fixes."""
    img = np.zeros((400, 400), np.uint8)
    cv2.rectangle(img, (200, 0), (400, 100), (100), -1)
    cv2.rectangle(img, (0, 100), (200, 200), (50), -1)
    cv2.rectangle(img, (200, 100), (400, 200), (150), -1)
    cv2.rectangle(img, (0, 200), (200, 300), (175), -1)
    cv2.rectangle(img, (0, 300), (200, 400), (200), -1)
    cv2.rectangle(img, (200, 200), (400, 400), (255), -1)
    return img


def show_histogram(image):
    """Histogramme calculé par Matplotlib (plt.hist).

    Prépare la figure ; l'appelant l'affiche avec plt.show().
    """
    fig = plt.figure(figsize=(6, 4))
    fig.suptitle("Histogram", fontsize=20)
    plt.xlabel("Color Value", fontsize=12)
    plt.ylabel("Number of Pixels", fontsize=12)
    plt.hist(image.ravel(), bins=256, range=(0, 256))
    return fig


def show_histogram_gray(image):
    """Histogramme calculé par OpenCV (cv2.calcHist) pour une image en niveaux de gris.

    Prépare la figure ; l'appelant l'affiche avec plt.show().
    """
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    fig = plt.figure(figsize=(6, 4))
    fig.suptitle("Histogram - using OpenCV", fontsize=18)
    plt.plot(hist)
    return fig


def show_histogram_gray_alt(image):
    """Histogramme calculé par Matplotlib (plt.hist), titre « using matplotlib ».

    Prépare la figure ; l'appelant l'affiche avec plt.show().
    """
    fig = plt.figure(figsize=(6, 4))
    fig.suptitle("Histogram - using matplotlib", fontsize=18)
    plt.hist(image.ravel(), bins=256, range=(0, 256))
    return fig


def show_histogram_color(image):
    """Histogramme des 3 canaux d'une image couleur BGR (plt.hist).

    Prépare la figure ; l'appelant l'affiche avec plt.show().
    """
    blue, green, red = cv2.split(image)
    # cv2.imshow("blue", blue)
    # cv2.imshow("green", green)
    # cv2.imshow("red", red)
    fig = plt.figure(figsize=(6, 4))
    fig.suptitle("Histogram", fontsize=18)
    plt.hist(blue.ravel(), bins=256, range=(0, 256), color="b", alpha=0.5)
    plt.hist(green.ravel(), bins=256, range=(0, 256), color="g", alpha=0.5)
    plt.hist(red.ravel(), bins=256, range=(0, 256), color="r", alpha=0.5)
    return fig
