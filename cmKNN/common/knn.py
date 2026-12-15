import cv2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_knn(X_train, y_train):
    knn = cv2.ml.KNearest_create()
    knn.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    return knn


def predict(knn, X, k):
    ret, result, neighbour, dist = knn.findNearest(X, k)
    return result.ravel()


def evaluate_k_values(knn, X, y, k_values):
    return [accuracy_score(y, predict(knn, X, k)) for k in k_values]


def print_report(y_test, res_test):
    print('Accuracy Score:', accuracy_score(y_test, res_test))
    print('Confusion Matrix:', confusion_matrix(y_test, res_test), sep='\n')
    print('Classification Report:', classification_report(y_test, res_test), sep='\n')
