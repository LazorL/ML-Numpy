# Neural Network From Scratch with NumPy

This project implements a fully connected neural network from scratch using only NumPy.
The goal of this project is to understand the core mechanism of neural networks, including parameter initialization, forward propagation, loss calculation, backpropagation, gradient descent, and model evaluation.

The model is trained on a 2D classification dataset. The dataset can be a simple three-class clustered dataset or a more complex spiral dataset. The network learns to classify each 2D point into one of three classes.

---

## Project Overview

This project does not use deep learning frameworks such as PyTorch or TensorFlow.
All core neural network components are manually implemented with NumPy.

Main components include:

* Data generation
* Train/test split
* One-hot encoding
* ReLU activation function
* Softmax output function
* Cross-entropy loss
* Forward propagation
* Backpropagation
* Gradient descent parameter update
* Training and testing accuracy evaluation
* Loss and accuracy curve visualization

---

## Neural Network Architecture

The neural network uses a fully connected feedforward structure:

```text
Input Layer: 2 features
Hidden Layer 1: 64 neurons, ReLU
Hidden Layer 2: 64 neurons, ReLU
Output Layer: 3 neurons, Softmax
```

The overall structure is:

```text
2 → 64 → 64 → 3
```

Each input sample is a 2D point:

```text
X = [x1, x2]
```

The output is a probability distribution over three classes:

```text
[probability_class_0, probability_class_1, probability_class_2]
```

The predicted class is selected using the highest probability.

---

## Dataset

The project supports two types of datasets.

### 1. Simple 2D Classification Dataset

This dataset contains three clusters of points:

```text
Class 0: points around the lower-left area
Class 1: points around the lower-right area
Class 2: points around the upper area
```

This dataset is useful for testing whether the neural network implementation works correctly.

### 2. Spiral Dataset

The spiral dataset is more complex and non-linear.
Different classes are arranged in spiral shapes, making the classification task harder.

This dataset is useful for showing the non-linear learning ability of the neural network.

---

## Project Structure

```text
neural-network-from-scratch-numpy/
│
├── src/
│   ├── data.py
│   ├── utils.py
│   ├── activations.py
│   ├── loss.py
│   ├── model.py
│   └── train.py
│
├── figures/
│   ├── spiral_dataset.png
│   ├── loss_curve.png
│   └── accuracy_curve.png
│
└── README.md
```

---

## File Description

### `data.py`

This file contains functions for generating datasets and splitting data into training and testing sets.

Main functions:

```python
create_simple_data()
create_spiral_data()
train_test_split()
```

### `utils.py`

This file contains helper functions.

Main functions:

```python
one_hot()
accuracy()
```

`one_hot()` converts class labels into one-hot encoded vectors.
`accuracy()` calculates the percentage of correctly predicted samples.

### `activations.py`

This file contains activation functions.

Main functions:

```python
relu()
relu_backward()
softmax()
```

`ReLU` is used in hidden layers.
`Softmax` is used in the output layer to convert raw scores into probabilities.

### `loss.py`

This file contains the loss function.

Main function:

```python
cross_entropy_loss()
```

Cross-entropy loss measures how far the model prediction is from the true label.

### `model.py`

This file contains the main neural network logic.

Main functions:

```python
initialize_parameters()
forward()
backward()
update_parameters()
```

`initialize_parameters()` creates the initial weights and biases.
`forward()` computes the prediction result.
`backward()` calculates gradients using backpropagation.
`update_parameters()` updates weights and biases using gradient descent.

### `train.py`

This file runs the full training process.

It includes:

```text
1. Generate dataset
2. Split data into training and testing sets
3. Initialize model parameters
4. Train the neural network
5. Evaluate train and test accuracy
6. Plot loss and accuracy curves
```

---

## Core Implementation

### Forward Propagation

The forward propagation process is:

```text
Z1 = XW1 + b1
A1 = ReLU(Z1)

Z2 = A1W2 + b2
A2 = ReLU(Z2)

Z3 = A2W3 + b3
A3 = Softmax(Z3)
```

`A3` is the final prediction probability.

---

### Loss Function

The project uses cross-entropy loss:

```text
Loss = -mean(sum(y_true * log(y_pred)))
```

The loss becomes smaller when the model gives a higher probability to the correct class.

---

### Backpropagation

Backpropagation calculates the gradients of each parameter:

```text
dW1, db1
dW2, db2
dW3, db3
```

For the output layer, the gradient is simplified as:

```text
dZ3 = A3 - y_true
```

Then gradients are propagated backward through each layer.

---

### Parameter Update

The model uses gradient descent:

```text
W = W - learning_rate * dW
b = b - learning_rate * db
```

The learning rate controls how large each update step is.

---

## How to Run

### 1. Install Dependencies

```bash
pip install numpy matplotlib
```

Or use a mirror source:

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy matplotlib
```

### 2. Run Training

```bash
python src/train.py
```

---

## Training Result

Example result on the simple dataset:

```text
Epoch 0, Loss: 1.0986, Accuracy: 0.3333
Epoch 100, Loss: 0.4941, Accuracy: 0.6667
Epoch 200, Loss: 0.0008, Accuracy: 1.0000

Final Result:
Train Accuracy: 1.0000
Test Accuracy: 1.0000
```

For the spiral dataset, the task is harder, so training may require more epochs and a larger hidden layer size.

Example settings:

```python
hidden_size1 = 64
hidden_size2 = 64
learning_rate = 0.5
epochs = 5000
```

---

## Visualization

The project generates visualizations such as:

```text
spiral_dataset.png
loss_curve.png
accuracy_curve.png
```

The loss curve shows whether the model is learning properly.
The accuracy curve shows whether the prediction performance improves during training.

---

## What I Learned

Through this project, I learned how a neural network works internally without relying on deep learning frameworks.

Important concepts practiced in this project include:

* How input data flows through neural network layers
* How weights and biases affect model prediction
* Why activation functions are needed
* How softmax converts scores into probabilities
* How cross-entropy loss measures prediction error
* How backpropagation calculates gradients
* How gradient descent updates model parameters
* How learning rate affects training stability
* How to evaluate model performance using train and test accuracy

---

## Future Improvements

Possible future improvements include:

* Add mini-batch gradient descent
* Add more activation functions such as sigmoid or tanh
* Add regularization to reduce overfitting
* Add decision boundary visualization
* Train the model on MNIST
* Save and load trained parameters
* Compare NumPy implementation with PyTorch implementation

---

## Summary

This project builds a complete neural network training pipeline from scratch using NumPy.
It starts from manually created 2D classification data and implements the full process of training a neural network, including forward propagation, loss calculation, backpropagation, parameter updates, and evaluation.

The project helps demonstrate a clear understanding of how neural networks learn from data at a low level.
