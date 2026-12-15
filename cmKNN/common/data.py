from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split


def load_data():
    X, y = make_blobs(n_samples=800, centers=2, cluster_std=6.8, random_state=2)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    return X, y, X_train, X_test, y_train, y_test


def load_mnist():
    path = Path.home() / '.keras/datasets/mnist.npz'
    if not path.is_file():
        print('Téléchargement de MNIST...', flush=True)
        url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
        with urlopen(url, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with np.load(path) as data:
        return (data['x_train'], data['y_train']), (data['x_test'], data['y_test'])


def flatten_images(images):
    return images.reshape(len(images), -1).astype(np.float32)
