import numpy as np


def create_simple_data():
    """
    创建一个简单的二维三分类数据集。

    X: 输入数据，shape = (样本数, 2)
    y: 标签，shape = (样本数,)
    """

    np.random.seed(42)

    # 第 0 类：集中在左下角
    class_0 = np.random.randn(100, 2) * 0.2 + np.array([-1, -1])

    # 第 1 类：集中在右下角
    class_1 = np.random.randn(100, 2) * 0.2 + np.array([1, -1])

    # 第 2 类：集中在上方
    class_2 = np.random.randn(100, 2) * 0.2 + np.array([0, 1])

    X = np.vstack([class_0, class_1, class_2])

    y = np.array(
        [0] * 100 +
        [1] * 100 +
        [2] * 100
    )

    return X, y


def train_test_split(X, y, test_ratio=0.2, seed=42):
    """
    手写训练集/测试集划分。

    test_ratio=0.2 表示：
    80% 数据用于训练
    20% 数据用于测试
    """

    np.random.seed(seed)

    num_samples = X.shape[0]
    indices = np.random.permutation(num_samples)

    test_size = int(num_samples * test_ratio)

    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


def create_spiral_data(points_per_class=100, num_classes=3, noise=0.2, seed=42):
    """
    创建二维螺旋分类数据。

    X shape = (points_per_class * num_classes, 2)
    y shape = (points_per_class * num_classes,)
    """

    np.random.seed(seed)

    X = np.zeros((points_per_class * num_classes, 2))
    y = np.zeros(points_per_class * num_classes, dtype=int)

    for class_id in range(num_classes):
        start = points_per_class * class_id
        end = points_per_class * (class_id + 1)

        radius = np.linspace(0.0, 1, points_per_class)

        theta = np.linspace(
            class_id * 4,
            (class_id + 1) * 4,
            points_per_class
        ) + np.random.randn(points_per_class) * noise

        X[start:end] = np.c_[
            radius * np.sin(theta),
            radius * np.cos(theta)
        ]

        y[start:end] = class_id

    return X, y