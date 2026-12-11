import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from pathlib import Path

import torch
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as functional
import copy

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    log_loss
)


### Get data
def get_train_test_fmnist_data():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])

    train_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )

    test_data = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform = transform,
    )

    return train_data, test_data


def generate_train_loader(train_data):
    """
    
    """
    generator = torch.Generator()
    generator.manual_seed(42)

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
        generator=generator,
    )

    return train_loader

def generate_test_loader(test_data):
    test_loader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False,
    )

    return test_loader

### models
# MLP
class simpleMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)

# CNN
class simpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            # Input: (batch, 1, 28, 28)
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Input(batch, 16, 14, 14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Input(batch, 32, 7, 7)
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)

### Train models
# MLP model
def train_mlp_model(train_data):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    
    torch.manual_seed(42)
    
    model = simpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5

    train_loader = generate_train_loader(train_data)

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            #1. Clear gradients from the previous batch
            optimizer.zero_grad()

            #2. Forward pass
            outputs = model(images)

            #3. Calculate prediction error
            loss = criterion(outputs, labels)

            #4. Backpropagation
            loss.backward()

            #5. Update model weights
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss / total:.4f} | "
            f"Accuracy: {100 * correct / total:.2f}%"
        )
    return model

# CNN model
def train_cnn_model(train_data):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    
    torch.manual_seed(42)
    
    model = simpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5

    train_loader = generate_train_loader(train_data)

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            #1. Clear gradients from the previous batch
            optimizer.zero_grad()

            #2. Forward pass
            outputs = model(images)

            #3. Calculate prediction error
            loss = criterion(outputs, labels)

            #4. Backpropagation
            loss.backward()

            #5. Update model weights
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss / total:.4f} | "
            f"Accuracy: {100 * correct / total:.2f}%"
        )
    return model

# Logistic regression model
def train_log_reg_model(train_data):
    X_train = train_data.data.numpy().reshape(-1, 28 * 28) / 255.0
    y_train = train_data.targets.numpy()

    model = Pipeline([
        ("classifier", LogisticRegression(
            max_iter=700,
            random_state=42,
            solver="lbfgs",
            C=1.0))
    ])

    model.fit(X_train, y_train)
    
    return model

### evaluation
# Label	Description
# 0	T-shirt/top
# 1	Trouser
# 2	Pullover
# 3	Dress
# 4	Coat
# 5	Sandal
# 6	Shirt
# 7	Sneaker
# 8	Bag
# 9	Ankle boot
def get_eval_by_label_no(model, test_data, label_no=3, log_reg_model = False):
    if log_reg_model:
        X_test = test_data.data.numpy().reshape(-1, 28 * 28) / 255.0
        y_test = test_data.targets.numpy()

        y_probs = model.predict_proba(X_test)[:, label_no]
        y_target = (y_test == label_no).astype(int)

        return y_probs, y_target

        
    model.eval()

    y_probs = []
    y_target = []

    test_loader = generate_test_loader(test_data)

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            probs = functional.softmax(outputs, dim = 1)

            y_probs.append(probs[:, label_no])
            y_target.append(labels)

    y_probs = torch.cat(y_probs).cpu().numpy()
    y_target = (torch.cat(y_target) == label_no).cpu().numpy()

    return y_probs, y_target

def get_evaluation_results(model, test_data, log_reg_model=False):
    total_loss = 0.0
    
    if log_reg_model:
        X_test = test_data.data.numpy().reshape(-1, 28 * 28) / 255.0
        y_true = test_data.targets.numpy()

        # Predicted classes
        y_pred = model.predict(X_test)
    
        # Predicted probabilities for all 10 classes
        y_probs = model.predict_proba(X_test)
    else:
    
        device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        
        model.eval()
    
        test_loader = generate_test_loader(test_data)
        
        all_predictions = []
        all_probabilities = []
        all_labels = []
        criterion = nn.CrossEntropyLoss()
    
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
    
                outputs = model(images)
                loss = criterion(outputs, labels)
    
                total_loss += loss.item() * labels.size(0)
    
                # predicted classes
                predictions = torch.argmax(outputs, dim=1)
    
                # predicted probabilites
                probs = torch.softmax(outputs, dim=1)
    
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
    
        y_pred = np.array(all_predictions)
        y_probs = np.array(all_probabilities)
        y_true = np.array(all_labels)

    results = {
        "Test Loss": log_loss(y_true, y_probs) if log_reg_model else total_loss / len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, average="macro"
        ),
        "Recall": recall_score(
            y_true, y_pred, average="macro"
        ),
        "F1-score": f1_score(
            y_true, y_pred, average="macro"
        ),
        "ROC-AUC": roc_auc_score(
            y_true, y_probs,
            multi_class="ovr",
            average="macro"
        )
    }

    cm = confusion_matrix(y_true, y_pred)

    return results, cm
            
    

### create noise labels
# create symmetric noise of entire dataset
def create_symmetric_noise(train_data, noise_rate: float):
    torch.manual_seed(42)
    num_classes = 10

    train_data_noisy = copy.deepcopy(train_data)
    
    # Save the original training labels
    original_labels = train_data_noisy.targets.clone()
    
    # Decide which labels to corrupt
    num_samples = len(original_labels)
    corrupt_mask = torch.rand(num_samples) < noise_rate
    
    # Generate random labels different from the original labels
    random_offsets = torch.randint(
        1, num_classes, (num_samples,)
    )
    
    noisy_labels = (
        original_labels + random_offsets
    ) % num_classes
        
    # Apply noise only to selected labels
    train_data_noisy.targets[corrupt_mask] = noisy_labels[corrupt_mask]

    return train_data_noisy

### create figures
def draw_confusion_matrix(cm, title):
    class_names = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot"
    ]
    
    plt.figure(figsize=(11, 9))
    
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

def draw_results(results_df):
    metrics = results_df.columns
    labels = results_df.index

    # Assign a consistent color to each noise condition
    cmap = plt.get_cmap("tab20c")

    color_indices = [
        [0],          # Group 1
        [4, 5, 6, 7], # Group 2
        [8, 9, 10, 11], # Group 3
        [12, 13, 14, 15] # Group 4
    ]
    
    colors = [
        cmap(i)
        for group in color_indices
        for i in group
    ]

    color_map = dict(zip(labels, colors))

    fig, axes = plt.subplots(
        1, len(metrics),
        figsize=(22, 5),
        sharey=True
    )

    for i, (ax, metric) in enumerate(zip(axes, metrics)):
        colors = [color_map[label] for label in results_df.index]

        ax.bar(results_df.index, results_df[metric], color=colors)

        ax.set_title(metric)
        ax.set_ylim(0, 1)

        # Remove subplot borders
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if i > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False, labelleft=False)

        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
    
    # Draw one continuous x-axis across all subplots
    fig.add_artist(
        plt.Line2D(
            [0.05, 0.98], [0.18, 0.18],
            transform=fig.transFigure,
            color="black",
            linewidth=1
        )
    )

    fig.supylabel("Score")
    fig.supxlabel("Noise condition", y=0.1)

    # Shared legend
    legend_handles = [
        Patch(facecolor=color_map[label], label=label)
        for label in labels
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False
    )
    
    plt.subplots_adjust(
        wspace=0.05,
        bottom=0.25,
        left=0.07,
        right=0.98
    )
    plt.show()

def draw_multiple_results(csv_files, file_name, is_image:bool):

    # Load all CSV files
    results = [
        pd.read_csv(file, index_col="Experiment")
        for file in csv_files
    ]

    metrics = results[0].columns
    if is_image:
        labels = [
            'Base Model',
            'Model with sym noise 5%',
            'Model with sym noise 10%',
            'Model with sym noise 15%',
            'Model with sym noise 20%',
        ]
    else:
        labels = [
            'Base Model',
            'Model with sym noise 5%',
            'Model with sym noise 10%',
            'Model with sym noise 15%',
            'Model with sym noise 20%',
            'Model with asym noise 5% Cl_1 & 5% Cl_0',
            'Model with asym noise 10% Cl_1 & 5% Cl_0',
            'Model with asym noise 15% Cl_1 & 5% Cl_0',
            'Model with asym noise 20% Cl_1 & 5% Cl_0',
            'Model with asym noise 5% Cl_0 & 5% Cl_1',
            'Model with asym noise 10% Cl_0 & 5% Cl_1',
            'Model with asym noise 15% Cl_0 & 5% Cl_1',
            'Model with asym noise 20% Cl_0 & 5% Cl_1',
        ]

    # Assign consistent colors
    cmap = plt.get_cmap("tab20c")

    color_indices = [
        [0], 
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ]

    colors = [
        cmap(i)
        for group in color_indices
        for i in group
    ]

    # Create one color for each row position
    bar_colors = colors[:len(labels)]

    # Create subplots
    n_files = len(csv_files)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(
        n_files,
        n_metrics,
        figsize=(22, 5 * n_files),
        sharey=True,
        squeeze=False
    )

    # Draw each CSV file
    for row, (results_df, file) in enumerate(zip(results, csv_files)):

        for col, metric in enumerate(metrics):

            ax = axes[row, col]

            bar_width = 0.15
            bar_spacing = 0.18

            x = np.arange(len(results_df)) * bar_spacing

            ax.bar(
                x,
                results_df[metric],
                width=bar_width,
                color=bar_colors
            )

            ax.set_title(metric, fontsize=16)
            ax.set_ylim(0, 1)

            # Remove subplot borders
            ax.spines["bottom"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if col > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(
                    axis="y",
                    left=False,
                    labelleft=False
                )

            ax.tick_params(
                axis="x",
                bottom=False,
                labelbottom=False
            )

            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)

        # Label each row with the CSV filename
        axes[row, 0].annotate(
            Path(file).stem.split("_")[1].upper(),
            xy=(-0.2, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=16,
            fontweight="normal"
        )

    # Shared y-axis label
    # fig.supylabel("Score")

    # Shared x-axis label
    # fig.supxlabel("Noise condition", y=0.1)

    # Shared legend
    legend_handles = [
        Patch(facecolor=bar_colors[i], label=label)
        for i, label in enumerate(labels)
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncol=5,
        frameon=False,
        fontsize=16
    )

    plt.subplots_adjust(
        wspace=0.05,
        hspace=0.25,
        bottom=0.12,
        left=0.10,
        right=0.98,
        top=0.95
    )

    plt.savefig(
        f"results/{file_name}.png",
        dpi=400,
        bbox_inches="tight"
    )

    plt.show()

def draw_compared_results(csv_files, file_name, is_image:bool, legend_y, legend_fontsize):

    # Load all CSV files
    results = [
        pd.read_csv(file, index_col="Experiment")
        for file in csv_files
    ]

    compared_results = []

    for df in results:
        compared_results_df = pd.DataFrame(columns=df.columns)
        for i in range (1, len(df)):
            row = (df.iloc[i] - df.iloc[0])/df.iloc[0] * 100
            # row.name = 
            compared_results_df.loc[df.iloc[i].name] = row

        compared_results.append(compared_results_df)


    metrics = results[0].columns
    if is_image:
        labels = [
            'Model with sym noise 5%',
            'Model with sym noise 10%',
            'Model with sym noise 15%',
            'Model with sym noise 20%',
        ]
    else:
        labels = [
            'Model with sym noise 5%',
            'Model with sym noise 10%',
            'Model with sym noise 15%',
            'Model with sym noise 20%',
            'Model with asym noise 5% Cl_1 & 5% Cl_0',
            'Model with asym noise 10% Cl_1 & 5% Cl_0',
            'Model with asym noise 15% Cl_1 & 5% Cl_0',
            'Model with asym noise 20% Cl_1 & 5% Cl_0',
            'Model with asym noise 5% Cl_0 & 5% Cl_1',
            'Model with asym noise 10% Cl_0 & 5% Cl_1',
            'Model with asym noise 15% Cl_0 & 5% Cl_1',
            'Model with asym noise 20% Cl_0 & 5% Cl_1',
        ]

    # Assign consistent colors
    cmap = plt.get_cmap("tab20c")

    color_indices = [
        [0, 1, 2, 3], 
        [4, 5, 6, 7],
        [8, 9, 10, 11]
    ]

    colors = [
        cmap(i)
        for group in color_indices
        for i in group
    ]

    # Create one color for each row position
    bar_colors = colors[:len(labels)]

    # Create subplots
    n_files = len(csv_files)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(
        n_files,
        n_metrics,
        figsize=(22, 5 * n_files),
        sharey=True,
        squeeze=False
    )

    # Draw each CSV file
    for row, (results_df, file) in enumerate(zip(compared_results, csv_files)):

        for col, metric in enumerate(metrics):

            ax = axes[row, col]

            bar_width = 0.15
            bar_spacing = 0.18

            x = np.arange(len(results_df)) * bar_spacing

            ax.bar(
                x,
                results_df[metric],
                width=bar_width,
                color=bar_colors
            )


            ax.set_title(metric, fontsize=16)
            # ax.set_ylim(0, 1)

            # Remove subplot borders
            ax.spines["bottom"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if col > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(
                    axis="y",
                    left=False,
                    labelleft=False
                )

            ax.tick_params(
                axis="x",
                bottom=False,
                labelbottom=False
            )

            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)

        # Label each row with the CSV filename
        axes[row, 0].annotate(
            Path(file).stem.split("_")[1].upper(),
            xy=(-0.2, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=16,
            fontweight="normal"
        )

    # Shared y-axis label
    # fig.supylabel("Score")

    # Shared x-axis label
    # fig.supxlabel("Noise condition", y=0.1)

    # Shared legend
    legend_handles = [
        Patch(facecolor=bar_colors[i], label=label)
        for i, label in enumerate(labels)
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=4,
        frameon=False,
        fontsize=legend_fontsize
    )

    plt.subplots_adjust(
        wspace=0.05,
        hspace=0.25,
        bottom=0.12,
        left=0.10,
        right=0.98,
        top=0.95
    )

    plt.savefig(
        f"results/{file_name}.png",
        dpi=400,
        bbox_inches="tight"
    )

    plt.show()
