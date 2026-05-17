# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Overview
This project builds a feed-forward neural network to predict **customer churn** — whether a telecom customer is likely to leave the service. The dataset (`customer_churn_nn.csv`) contains structured customer behavior features including tenure, charges, login activity, and satisfaction scores.

## Repository Structure
```
part-1-neural-network-analysis/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_comparison_table.csv
    ├── model_comparison_table.png
    ├── evaluation_outputs.png
    └── target_distribution.png
```

## Dataset
| Property | Detail |
|---|---|
| File | `customer_churn_nn.csv` |
| Target | `churn` (0 = Retained, 1 = Churned) |
| Categorical Features | `region`, `plan_type`, `contract_type`, `payment_method` |
| Numerical Features | tenure, monthly charges, login days, support tickets, delays, data usage, satisfaction score, complaint recency, discounts, referrals |
| Identifier | `customer_id` (excluded from training) |

## Setup
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## Tasks Completed
- **Task 1** – Dataset exploration: shape, dtypes, missing values, statistics, target distribution
- **Task 2** – Preprocessing: missing value imputation, one-hot encoding, StandardScaler, 80/20 train-test split
- **Task 3** – Feed-forward neural network (Input → Dense(64,ReLU) → Dropout → Dense(32,ReLU) → Dropout → Dense(1,Sigmoid))
- **Task 4** – Training with EarlyStopping; accuracy/loss curves, confusion matrix, classification report, ROC-AUC
- **Task 5** – 6 hyperparameter experiments with comparison table and bar chart
- **Task 6** – Reflection on weights/biases, activations, learning rate, overfitting/underfitting

## Hyperparameter Experiments
| Experiment | Layers | Activation | LR | Batch |
|---|---|---|---|---|
| Baseline | [64, 32] | relu | 0.001 | 32 |
| Deeper Net | [128, 64, 32] | relu | 0.001 | 32 |
| High LR | [64, 32] | relu | 0.01 | 32 |
| Low LR | [64, 32] | relu | 0.0001 | 32 |
| Large Batch | [64, 32] | relu | 0.001 | 128 |
| Tanh Activation | [64, 32] | tanh | 0.001 | 32 |

## Final Reflection

### Role of Weights and Biases
Weights determine the contribution of each input to a neuron's output. During forward pass, each input is multiplied by its weight and summed. Biases shift the activation, allowing the network to activate even when all inputs are zero. Through backpropagation and gradient descent, both are iteratively updated to reduce the loss function — this is the core of how neural networks "learn".

### Why Activation Functions Are Required
Without activation functions, stacking multiple layers collapses into a single linear transformation — no matter how deep the network. Activation functions like **ReLU** introduce non-linearity, enabling the network to learn complex, curved decision boundaries required for real-world classification tasks.

### Effect of Learning Rate
- **Too High (0.01):** Optimizer overshoots minima; training loss oscillates and the model may diverge.
- **Too Low (0.0001):** Convergence is very slow; the model risks underfitting within a fixed epoch budget.
- **Optimal (~0.001 with Adam):** Smooth, stable convergence with good generalization.

### Underfitting vs Overfitting
The baseline model achieves balanced train/validation curves — a healthy sign. The High LR experiment shows unstable validation loss (overfitting behavior). The Low LR model shows underfitting — lower accuracy and slower improvement. Dropout (0.3) and EarlyStopping effectively regularized the baseline model.
