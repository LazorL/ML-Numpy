import matplotlib.pyplot as plt

from data import create_simple_data, train_test_split, create_spiral_data
from model import initialize_parameters, forward, backward, update_parameters
from loss import cross_entropy_loss
from utils import accuracy

def plot_dataset(X, y):
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, s=30)
    plt.title("Spiral Classification Dataset")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.savefig("spiral_dataset.png")
    plt.show()

def train():
    X, y = create_spiral_data(
        points_per_class=150,
        num_classes=3,
        noise=0.25,
        seed=42
    )

    plot_dataset(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_ratio=0.2,
        seed=42
    )

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    params = initialize_parameters(
        input_size=2,
        hidden_size1=64,
        hidden_size2=64,
        output_size=3
    )

    learning_rate = 0.5
    epochs = 5000

    train_loss_history = []
    train_acc_history = []
    test_loss_history = []
    test_acc_history = []

    for epoch in range(epochs):
        y_train_pred, cache = forward(X_train, params)

        train_loss = cross_entropy_loss(y_train_pred, y_train)
        train_acc = accuracy(y_train_pred, y_train)

        grads = backward(y_train, params, cache)
        params = update_parameters(params, grads, learning_rate)

        y_test_pred, _ = forward(X_test, params)

        test_loss = cross_entropy_loss(y_test_pred, y_test)
        test_acc = accuracy(y_test_pred, y_test)

        train_loss_history.append(train_loss)
        train_acc_history.append(train_acc)
        test_loss_history.append(test_loss)
        test_acc_history.append(test_acc)

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch}, "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
            )

    y_train_pred, _ = forward(X_train, params)
    y_test_pred, _ = forward(X_test, params)

    print("\nFinal Result:")
    print("Train Loss:", cross_entropy_loss(y_train_pred, y_train))
    print("Train Accuracy:", accuracy(y_train_pred, y_train))
    print("Test Loss:", cross_entropy_loss(y_test_pred, y_test))
    print("Test Accuracy:", accuracy(y_test_pred, y_test))

    plot_curves(
        train_loss_history,
        test_loss_history,
        train_acc_history,
        test_acc_history
    )

    return params


def plot_curves(train_loss, test_loss, train_acc, test_acc):
    plt.figure()
    plt.plot(train_loss, label="Train Loss")
    plt.plot(test_loss, label="Test Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("loss_curve.png")
    plt.show()

    plt.figure()
    plt.plot(train_acc, label="Train Accuracy")
    plt.plot(test_acc, label="Test Accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("accuracy_curve.png")
    plt.show()


if __name__ == "__main__":
    train()