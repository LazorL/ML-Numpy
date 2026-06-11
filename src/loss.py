import numpy as np
from utils import one_hot


def cross_entropy_loss(y_pred, y_true):
    """
    交叉熵损失函数。

    y_pred: softmax 输出的概率，shape = (样本数, 类别数)
    y_true: 真实标签，可以是普通标签，也可以是 one-hot 标签
    """

    if y_true.ndim == 1:
        y_true = one_hot(y_true, num_classes=y_pred.shape[1])

    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)

    loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    return loss