import matplotlib.pyplot as plt
import numpy as np


def sample_cluster(X, y):
    fig = plt.figure(figsize=(8, 5))
    A = X[y == 0]
    B = X[y == 1]
    plt.scatter(A[:, 0], A[:, 1], s=20, marker='o', c='tab:olive', label='Classe 0')
    plt.scatter(B[:, 0], B[:, 1], s=20, marker='x', c='tab:cyan', label='Classe 1')
    plt.title('Sample cluster')
    plt.legend()
    return fig


def plot_steps(steps):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for ax, (title, X, y) in zip(axes.flat, steps):
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=15)
        ax.set_title(title)
    return fig


def plot_accuracies(k_values, train_accuracies, test_accuracies):
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    ax.plot(k_values, train_accuracies, color='#2a78d6', linewidth=2, label='Training set')
    ax.plot(k_values, test_accuracies, color='#eb6834', linewidth=2, label='Testing set')
    ax.set(title='Accuracy du KNN selon k', xlabel='k value', ylabel='accuracy')
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def show_random_digits(X, Y, row, col):
    fig, axarr = plt.subplots(row, col, figsize=(6, 6))
    for i in range(row):
        mask = Y == i
        X1, Y1 = X[mask], Y[mask]
        for j in range(col):
            index = np.random.randint(X1.shape[0])
            axarr[i, j].imshow(X1[index], cmap='binary')
            axarr[i, j].text(0.5, 1, str(Y1[index]), fontsize=12, c='g')
            axarr[i, j].axis('off')
    return fig


def show_random_result(X, Y, row, col, pred):
    fig, axarr = plt.subplots(row, col, figsize=(6, 6))
    for i in range(row):
        for j in range(col):
            index = np.random.randint(X.shape[0])
            axarr[i, j].imshow(X[index], cmap='binary')
            axarr[i, j].axis('off')
            axarr[i, j].text(0.5, 1, str(Y[index]), fontsize=12, c='g')
            axarr[i, j].text(10, 1, '(' + str(pred[index]) + ')', fontsize=12, c='r')
    return fig


def show_predictions(X, y_true, y_pred, title, row=3, col=6):
    fig, axarr = plt.subplots(row, col, figsize=(9, 5.5), layout='constrained')
    for ax in axarr.flat:
        ax.axis('off')
    for ax, image, true, pred in zip(axarr.flat, X, y_true, y_pred):
        ax.imshow(image, cmap='binary')
        ax.set_title(f'prédit {int(pred)} / vrai {int(true)}', fontsize=9, c='g' if pred == true else 'r')
    fig.suptitle(title)
    return fig
