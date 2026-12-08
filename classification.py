
# Machine Learning II: Classification and Model Evaluation

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Function to load the dataset
def load_dataset():
    iris = load_iris()

    X = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    y = iris.target

    return X, y, iris.target_names


# Function to train and evaluate the models
def train_models(X_train, X_test, y_train, y_test):

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results = []
    trained_models = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, average="weighted",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4)
        })

        trained_models[name] = model

    results_df = pd.DataFrame(results)

    return results_df, trained_models


# Function to display the confusion matrix
def display_confusion_matrix(
    best_model, X_test, y_test, target_names
):

    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names
    )

    display.plot(cmap="Blues")

    plt.title("Confusion Matrix of Best Model")
    plt.show()


# Function to execute the classification process
def classification():

    X, y, target_names = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    results_df, trained_models = train_models(
        X_train, X_test, y_train, y_test
    )

    print("\nClassification Model Comparison")
    print(results_df.to_string(index=False))

    best_model_name = results_df.loc[
        results_df["F1-Score"].idxmax(),
        "Model"
    ]

    best_model = trained_models[best_model_name]

    print("\nBest Model:", best_model_name)

    print("\nConfusion Matrix:")

    display_confusion_matrix(
        best_model,
        X_test,
        y_test,
        target_names
    )

    print("\nExplanation:")
    print(
        best_model_name,
        "was selected because it achieved the highest "
        "weighted F1-score among the three models."
    )


classification()
