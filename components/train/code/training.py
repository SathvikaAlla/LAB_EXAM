import os
import argparse
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
import mlflow
import mlflow.sklearn

def train_and_log(args, X_train, y_train, X_test, y_test):
    # Log params
    mlflow.log_param("max_depth", args.max_depth)
    mlflow.log_param("min_samples_split", args.min_samples_split)
    mlflow.log_param("min_samples_leaf", args.min_samples_leaf)
    mlflow.log_param("random_state", args.random_state)

    clf = DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )

    mlflow.log_metric("accuracy", acc)
    for label, metrics in report.items():
        if label in ("accuracy", "macro avg", "weighted avg"):
            continue
        mlflow.log_metric(f"precision_{label}", float(metrics["precision"]))
        mlflow.log_metric(f"recall_{label}", float(metrics["recall"]))
        mlflow.log_metric(f"f1_{label}", float(metrics["f1-score"]))

    macro = report["macro avg"]
    mlflow.log_metric("macro_precision", float(macro["precision"]))
    mlflow.log_metric("macro_recall", float(macro["recall"]))
    mlflow.log_metric("macro_f1", float(macro["f1-score"]))

    os.makedirs(args.output_model, exist_ok=True)
    model_path = os.path.join(args.output_model, "model")
    # For a pipeline output folder, use save_model rather than log_model
    mlflow.sklearn.save_model(clf, model_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_ready", type=str)
    parser.add_argument("--test_ready", type=str)
    parser.add_argument("--target_col", type=str, default="house_affiliation")

    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--min_samples_split", type=int, default=2)
    parser.add_argument("--min_samples_leaf", type=int, default=1)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument("--output_model", type=str, required=True)  # folder for registered model
    args = parser.parse_args()

    # Load data
    X_train_path = os.path.join(args.train_ready, "X_train.csv")
    y_train_path = os.path.join(args.train_ready, "y_train.csv")
    X_test_path  = os.path.join(args.test_ready, "X_test.csv")
    y_test_path  = os.path.join(args.test_ready, "y_test.csv")

    for p in [X_train_path, y_train_path, X_test_path, y_test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path)[args.target_col].astype(str)
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path)[args.target_col].astype(str)
    
    run =  mlflow.active_run()
    if run is None:
        with mlflow.start_run():
            train_and_log(args, X_train, y_train, X_test, y_test)
    else:
        train_and_log(args, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
