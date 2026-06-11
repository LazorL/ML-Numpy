import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from module_pytorch import SpiralNet

from data import create_spiral_data, train_test_split


def accuracy(model, X, y):
    model.eval()

    with torch.no_grad():
        logits = model(X)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean().item()

    return acc


def main():
    # 1. 读取原来的数据
    X, y = create_spiral_data()

    # 如果 y 是 one-hot，需要打开这一行
    # y = y.argmax(axis=1)

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # 2. numpy 转 torch tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # 3. 包装成 Dataset 和 DataLoader
    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    # 4. 创建模型
    model = SpiralNet(
        input_dim=2,
        hidden_dim=32,
        output_dim=3
    )

    # 5. loss 和 optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    losses = []

    # 6. 训练
    epochs = 1000

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        losses.append(avg_loss)

        if epoch % 100 == 0:
            train_acc = accuracy(model, X_train, y_train)
            test_acc = accuracy(model, X_test, y_test)

            print(
                f"Epoch {epoch}, "
                f"Loss: {avg_loss:.4f}, "
                f"Train Accuracy: {train_acc:.4f}, "
                f"Test Accuracy: {test_acc:.4f}"
            )

    # 7. 保存 loss 曲线
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")

    plt.show()


if __name__ == "__main__":
    main()