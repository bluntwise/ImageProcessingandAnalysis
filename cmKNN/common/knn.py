import cv2
from sklearn.metrics import accuracy_score


def train_knn(X_train, y_train):
    knn = cv2.ml.KNearest_create()
    knn.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    return knn


def predict(knn, X, k):
    ret, result, neighbour, dist = knn.findNearest(X, k)
    return result.ravel()


def evaluate_k_values(knn, X, y, k_values):
    return [accuracy_score(y, predict(knn, X, k)) for k in k_values]
