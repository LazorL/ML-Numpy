import numpy as np

from activations import relu, softmax, relu_backward
from src.utils import one_hot


def initialize_parameters(input_size, hidden_size1, hidden_size2, output_size, seed=42):
    """
    初始化神经网络参数。

    网络结构：
    input_size → hidden_size1 → hidden_size2 → output_size
    """

    np.random.seed(seed)

    params = {
        "W1": np.random.randn(input_size, hidden_size1) * 0.01,
        "b1": np.zeros((1, hidden_size1)),

        "W2": np.random.randn(hidden_size1, hidden_size2) * 0.01,
        "b2": np.zeros((1, hidden_size2)),

        "W3": np.random.randn(hidden_size2, output_size) * 0.01,
        "b3": np.zeros((1, output_size))
    }

    return params


def forward(X, params):
    """
    前向传播。
    输入 X，输出每个类别的预测概率。
    """

    W1 = params["W1"]
    b1 = params["b1"]
    W2 = params["W2"]
    b2 = params["b2"]
    W3 = params["W3"]
    b3 = params["b3"]

    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = relu(Z2)

    Z3 = A2 @ W3 + b3
    A3 = softmax(Z3)

    cache = {
        "X": X,
        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "A2": A2,
        "Z3": Z3,
        "A3": A3
    }

    return A3, cache


def backward(y_true, params, cache):
    """
    反向传播。
    根据 loss 对每一层参数求梯度。
    """

    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    Z2 = cache["Z2"]
    A2 = cache["A2"]
    A3 = cache["A3"]

    W2 = params["W2"]
    W3 = params["W3"]

    m = X.shape[0]

    # 如果 y_true 是 [0, 1, 2] 这种标签，先转成 one-hot
    if y_true.ndim == 1:
        y_true = one_hot(y_true, num_classes=A3.shape[1])

    # 输出层梯度
    dZ3 = A3 - y_true
    dW3 = A2.T @ dZ3 / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    # 第二个隐藏层梯度
    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * relu_backward(Z2)
    dW2 = A1.T @ dZ2 / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # 第一个隐藏层梯度
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_backward(Z1)
    dW1 = X.T @ dZ1 / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    grads = {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
        "dW3": dW3,
        "db3": db3
    }

    return grads

def update_parameters(params, grads, learning_rate):
    """
    使用梯度下降更新参数。
    """

    params["W1"] -= learning_rate * grads["dW1"]
    params["b1"] -= learning_rate * grads["db1"]

    params["W2"] -= learning_rate * grads["dW2"]
    params["b2"] -= learning_rate * grads["db2"]

    params["W3"] -= learning_rate * grads["dW3"]
    params["b3"] -= learning_rate * grads["db3"]

    return params