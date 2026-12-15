import matplotlib.pyplot as plt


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
