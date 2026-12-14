# Classification Performance Under Label Noise

An experimental study investigating how different types and levels of label noise affect the performance of machine learning classification models across tabular and image datasets.

Please cite at:
P. Chau, “Impact of label noise on classification model performance,” Zenodo, Dec. 2026. doi: 10.5281/ZENODO.25200929.

## Overview

Label noise occurs when class labels in a dataset are incorrect or unreliable. It can arise from human annotation errors, automated labeling systems, or limitations in data collection. Since supervised learning algorithms rely on labeled training data, incorrect labels can affect model training and predictive performance.

This project investigates the impact of label noise on classification performance by introducing controlled noise into training labels and evaluating multiple classification algorithms under different noise conditions.

The experiments use two datasets with different characteristics:

- **Adult Census Income:** A tabular binary classification dataset.
- **Fashion-MNIST:** A grayscale image classification dataset containing 10 clothing categories.

The primary objective is to examine how model performance changes under different noise conditions and whether certain model architectures are more sensitive to label corruption than others.

## Datasets

### 1. Adult Census Income

A tabular dataset used for binary classification, where the objective is to predict whether an individual's annual income exceeds $50,000.

- **Task:** Binary classification
- **Classes:** `<=50K` and `>50K`
- **Data type:** Tabular

Models evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Multilayer Perceptron (MLP)

### 2. Fashion-MNIST

A benchmark image dataset consisting of grayscale images of clothing items across 10 categories.

- **Task:** Multiclass classification
- **Number of classes:** 10
- **Image dimensions:** 28 × 28 pixels
- **Data type:** Grayscale images

Models evaluated:

- Logistic Regression
- Multilayer Perceptron (MLP)
- Convolutional Neural Network (CNN)

## Experimental Methodology

### Label Noise Injection

Label noise is introduced into the training labels while keeping the test labels unchanged. This allows model performance to be evaluated against the original ground-truth labels.

Two noise settings are investigated using the Adult Census Income dataset:

**Symmetric label noise**

Labels are randomly flipped without favoring a particular class.

**Asymmetric label noise**

Label corruption depends on the original class, allowing the effects of class-specific noise to be examined.

For Fashion-MNIST, a random-offset label corruption strategy is used to investigate multiclass classification under different noise rates.

Noise levels are varied across experiments to examine how increasing label corruption influences model performance.

### Evaluation Metrics

Models are evaluated using multiple classification metrics to capture different aspects of predictive performance.

| Metric                                 | Description                                                                   |
| -------------------------------------- | ----------------------------------------------------------------------------- |
| Precision                              | Proportion of positive predictions that are correct                           |
| Recall                                 | Proportion of actual positive instances correctly identified                  |
| F1-score                               | Harmonic mean of precision and recall                                         |
| Balanced Accuracy                      | Average recall across classes                                                 |
| ROC-AUC                                | Ability to distinguish between classes across decision thresholds             |
| PR-AUC                                 | Area under the precision-recall curve                                         |
| Matthews Correlation Coefficient (MCC) | Overall classification quality accounting for all confusion matrix categories |
| Log Loss                               | Measures the quality of predicted probabilities                               |
| RAD                                    | Relative accuracy difference                                                  |
| An-A0                                  | Additional experimental evaluation metric                                     |

Using multiple metrics helps identify performance changes that may not be apparent from accuracy-related measures alone.

## Repository Structure

```text
label-noise-evaluation/
│
├── libs/                       # Supporting modules
│
├── compare_models.ipynb        # Model comparison
├── decision_tree_adult.ipynb   # Decision Tree experiments
├── log_reg_adult.ipynb         # Logistic Regression (Adult)
├── random_forest_adult.ipynb   # Random Forest experiments
├── xgboost_adult.ipynb         # XGBoost experiments
├── mlp_adult.ipynb             # MLP (Adult)
│
├── log_reg_fmnist.ipynb        # Logistic Regression (Fashion-MNIST)
├── mlp_fmnist.ipynb            # MLP (Fashion-MNIST)
├── cnn_fmnist.ipynb            # CNN experiments
│
├── draw_results.ipynb          # Experimental result visualization
│
└── README.md
```

## Technologies

- **Python 3.12**
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- PyTorch
- Matplotlib
- Jupyter Notebook

## Getting Started

### Prerequisites

- Python 3.12 or a compatible Python environment
- Jupyter Notebook or JupyterLab
- Required Python libraries

### Installation

Clone the repository:

```bash
git clone https://github.com/PhucNChau/label-noise-evaluation.git

cd label-noise-evaluation
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install numpy pandas scikit-learn xgboost torch torchvision matplotlib jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook corresponding to the experiment you want to reproduce.

**Note:** Some experiments may require downloading their respective datasets and executing supporting modules from the `libs/` directory. Follow the setup and data-loading instructions within each notebook.

## License

No license has been specified for this repository yet. Please check the repository's license before reusing or redistributing its code.

## Author

**Phuc Chau**

GitHub: [@PhucNChau](https://github.com/PhucNChau)
