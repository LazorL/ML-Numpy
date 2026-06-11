import numpy as np


def one_hot(y, num_classes=None):
    """
    把标签 y 转成 one-hot 格式。

    例如：
    y = [0, 2, 1]

    转成：
    [
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0]
    ]
    """

    y = np.asarray(y, dtype=int)

    if num_classes is None:
        num_classes = np.max(y) + 1

    result = np.zeros((y.shape[0], num_classes))
    result[np.arange(y.shape[0]), y] = 1

    return result


def accuracy(y_pred, y_true):
    """
    计算分类准确率。

    y_pred: 模型输出的概率，shape = (样本数, 类别数)
    y_true: 真实标签，shape = (样本数,)
    """

    predicted_labels = np.argmax(y_pred, axis=1)
    acc = np.mean(predicted_labels == y_true)

    return acc