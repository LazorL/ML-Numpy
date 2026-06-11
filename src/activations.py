import numpy as np

"""rectified linear Unit: ReLu"""


def relu(x):
    """
    ReLU 激活函数。
    小于 0 的变成 0，大于 0 的保持不变。
    """

    return np.maximum(0, x)


def relu_backward(x):
    """
    ReLU 的导数。
    x > 0 的位置导数是 1
    x <= 0 的位置导数是 0
    """

    return (x > 0).astype(float)


def softmax(x):
    """
    Softmax 函数。
    把模型输出转换成概率。
    每一行的概率和应该等于 1。
    """

    shifted_x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(shifted_x)

    return exp_x / np.sum(exp_x, axis=1, keepdims=True)