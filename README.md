# Credit Card Fraud Detection with Neural Networks

## Project Overview
This project builds a **Neural Network model** to detect fraudulent credit card transactions.  
The dataset used is the **Credit Card Fraud Detection dataset**, which contains highly imbalanced data where fraudulent transactions are very rare.

The goal of the project is to train a model that can **identify fraudulent transactions while minimizing false detections**.

The full implementation code is available in the notebook: 

### [View the code (Pytorch) ](Fraud-detection(pytorch).ipynb)
---

## Dataset

The dataset contains credit card transactions made by European cardholders.

**Main characteristics:**

- **284,807 total transactions**
- **492 fraudulent transactions**
- **30 numerical features**
- Target column: **Class**
  - `0` → Legitimate transaction
  - `1` → Fraudulent transaction

The dataset is **highly imbalanced**, making fraud detection a challenging classification problem.

---

## Model

A **Feedforward Neural Network** was implemented using **TensorFlow/Keras**.

**Architecture:**

- Input layer with **30 features**
- Two hidden layers with **ReLU activation**
- Output layer with **Sigmoid activation**
- Loss function: **Binary Cross-Entropy**
- Optimizer: **Adam**

**Evaluation metrics:**

- AUC
- Precision
- Recall

These metrics are more suitable for **imbalanced datasets** than accuracy.

---

## Learning Process

### Forward Propagation
During forward propagation, the input features pass through each layer of the neural network. At each layer, the inputs are multiplied by weights, added to biases, and passed through an activation function until the model produces a prediction.

### Error Computation
The predicted output is compared with the true label using a loss function such as **binary cross-entropy**. The loss measures how far the prediction is from the correct value.

### Backpropagation
Backpropagation computes how much each weight contributed to the error by propagating the loss backward through the network using gradients.

### Weight Updates
An optimizer such as **Adam** updates the weights by adjusting them in the direction that reduces the loss. This process repeats over multiple epochs, gradually improving the model.

---

## Model Evaluation

The trained model is evaluated on a **test dataset** using metrics suitable for fraud detection:

- **AUC (Area Under ROC Curve)** – measures the model’s ability to distinguish fraud from legitimate transactions.
- **Precision** – how many predicted frauds are actually fraud.
- **Recall** – how many real frauds the model successfully detects.

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook

