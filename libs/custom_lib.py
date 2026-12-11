import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    roc_curve,
    f1_score,
    balanced_accuracy_score,
    average_precision_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split



### Helper functions to create noise in data
def create_symmetric_noise(data, noise_rate: float):
    data_noisy = data.copy()
    
    # Random number generator
    rng = np.random.default_rng(42)
    
    # Randomly select indices
    flip_indices = rng.choice(
    len(data),
    size=int(len(data) * noise_rate),
    replace=False
    )


    data_noisy.iloc[flip_indices] = 1 - data_noisy.iloc[flip_indices]
    return data_noisy


def create_asymmetric_noise(data, noise_rate_0: float, noise_rate_1: float):
    data_noisy = data.copy()
    
    # Random number generator
    rng = np.random.default_rng(42)
    
    # Flip class of 0
    idx0 = np.where(data == 0)[0]
    
    flip0 = rng.choice(
        idx0,
        size=int(len(idx0) * noise_rate_0),
        replace=False
    )
    data_noisy.iloc[flip0] = 1
    
    # Flip class 1
    idx1 = np.where(data == 1)[0]
    flip1 = rng.choice(
        idx1,
        size=int(len(idx1) * noise_rate_1),
        replace=False
    )
    data_noisy.iloc[flip1] = 0
    
    return data_noisy


    
### Get metrics from models
def get_feature_coefficients(model): 
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    
    coefficients = model.named_steps["classifier"].coef_[0]
    
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients
    })

    importance = importance.sort_values(
        by="Coefficient",
        key=abs,
        ascending=False
    )
    return importance

def print_prediction_results(y_test, y_pred):
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, output_dict=False))

def get_model_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    ba = balanced_accuracy_score(y_test, y_pred)
    ap = average_precision_score(y_test, y_prob)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    return {
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-score': round(f1, 4),
        'Balanced Accuracy': round(ba, 4),
        'ROC-AUC': round(auc, 4),
        'PR-AUC (AP)': round(ap, 4),
        'MCC': round(mcc, 4),
    }


### Instantiate and Train models
def train_log_reg_model(X_train, y_train):
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns

    categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    return model

def train_decision_tree_model(X_train, y_train, depth=3):
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns

    categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("dt_classifier", DecisionTreeClassifier(max_depth=depth, random_state=42)),
    ])
    model.fit(X_train, y_train)
    
    return model

def train_random_forest_model(X_train, y_train, depth=3):
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns

    categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("rf_classifier", RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=42, n_jobs=3)),
    ])
    model.fit(X_train, y_train)
    
    return model

def train_xgboost_model(X_train, y_train, depth=3):
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns

    categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("rf_classifier", XGBClassifier(
            n_estimators=100,
            max_depth=depth,
            random_state=42,
            n_jobs=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss")),
    ])
    model.fit(X_train, y_train)
    
    return model

def train_simple_mlp_model(X_train, y_train):
    # multilayer perceptron
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns

    categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("rf_classifier", MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            max_iter=200,
            early_stopping=True,
            random_state=42,
            solver='adam',
        )),
    ])
    model.fit(X_train, y_train)
    
    return model
    
### Get data from files and split data
def get_adult_data():
    columns = [
        "age", "workclass", "fnlwgt", "education",
        "education-num", "marital-status", "occupation",
        "relationship", "race", "sex", "capital-gain",
        "capital-loss", "hours-per-week",
        "native-country", "income"
    ]
    
    adult_train = pd.read_csv(
        "adult/adult.data",
        header=None,
        names=columns,
        skipinitialspace=True,
        na_values="?"
    )
    
    adult_test = pd.read_csv(
        "adult/adult.test",
        header=None,
        names=columns,
        skiprows=1,
        skipinitialspace=True,
        na_values="?"
    )
    
    adult_test["income"] = adult_test["income"].str.rstrip(".")
    
    adult = pd.concat([adult_train, adult_test], ignore_index=True)

    # drop duplicates
    adult = adult.drop_duplicates().reset_index(drop=True)

    # set na values to unknown
    adult.loc[adult['workclass'].isna(), 'workclass'] = 'Unknown'
    adult.loc[adult['occupation'].isna(), 'occupation'] = 'Unknown'
    adult.loc[adult['native-country'].isna(), 'native-country'] = 'Unknown'

    # change target column name
    adult['income-greater-than-50K'] = np.where(adult['income'] == '>50K', 1, 0)
    adult = adult.drop("income", axis=1)

    # drop fnlwgt b/c weak correlation with target
    
    adult = adult.drop("fnlwgt", axis=1)
    
    X = adult.drop(columns=["income-greater-than-50K"])
    y = adult["income-greater-than-50K"]

    return X, y

def get_train_test_adult_data():
    X, y = get_adult_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


### Plot figures
def plot_roc_curve(y_test, y_prob, threshold, label=None):
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    # Find the ROC point corresponding to the requested threshold
    i = np.argmin(np.abs(thresholds - threshold))
    selected_fpr = fpr[i]
    selected_tpr = tpr[i]
    actual_threshold = thresholds[i]
    
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, linewidth=2, label=label)
    plt.plot([0, 1], [0, 1], 'k--') # dashed diagonal

    # show the selected threshold
    plt.scatter(selected_fpr, selected_tpr, s=30, color='red', zorder=3)

    # Label the point
    plt.annotate(
        f'Threshold = {actual_threshold:.2f}',
        (selected_fpr, selected_tpr),
        xytext=(10, 10),
        textcoords='offset points'
    )
        
    plt.axis((0.0, 1.0, 0.0, 1.0))
    plt.xlabel('False Positive Rate (Fall-Out)', fontsize=16)
    plt.ylabel('True Positive Rate (Recall)', fontsize=16)
    plt.grid(True)
    plt.show()
