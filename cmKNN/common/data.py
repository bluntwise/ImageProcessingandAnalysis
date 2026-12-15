import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split


def load_data():
    X, y = make_blobs(n_samples=800, centers=2, cluster_std=6.8, random_state=2)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    return X, y, X_train, X_test, y_train, y_test
