import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
import warnings
import sys
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module='lightgbm')

data_dir = Path(__file__).resolve().parent
hours_list = [24]
num = 50
for hour in hours_list:
    input_file = data_dir / f'{hour}_{num}_Other_merged_output_time.csv'
    output_file = data_dir / f'{hour}_S0_0.5_1_Other{num}_time.txt'

    sys.stdout = open(output_file, 'w')

    print(f"=== Running Classification for {input_file.name} ===")

    data = pd.read_csv(input_file)
    X = data[['S0.0', 'S0.2','S0.7','S0.9', 'S1.0', 'value_b', 'value_d', 'value_c', 'value_e', 'value_pr']]
    y = data.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    models = {
        "LightGBM": LGBMClassifier(verbosity=-1),
        "Random Forest": RandomForestClassifier(),
        "Naive Bayes": GaussianNB(),
        "Gradient Boosting": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "Decision Tree": DecisionTreeClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(probability=True),
        "K-Nearest Neighbors": KNeighborsClassifier()
    }

    model_results = {}
    n_trials = 10

    for model_name, model in models.items():
        print(f"\nTraining {model_name} for {n_trials} trials...")

        accuracies, f1_scores, precisions, recalls, pr_values, roc_aucs, times = [], [], [], [], [], [], []
        all_fprs, all_tprs, all_precisions, all_recalls = [], [], [], []
        confusion_matrices = []

        for _ in range(n_trials):
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time

            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            accuracies.append(accuracy_score(y_test, y_pred))
            f1_scores.append(f1_score(y_test, y_pred))
            precisions.append(precision_score(y_test, y_pred))
            recalls.append(recall_score(y_test, y_pred))
            pr_values.append(average_precision_score(y_test, y_pred_proba))
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_aucs.append(auc(fpr, tpr))
            all_fprs.append(np.interp(np.linspace(0, 1, 100), fpr, tpr))
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            all_precisions.append(np.interp(np.linspace(0, 1, 100), recall[::-1], precision[::-1]))
            times.append(training_time)
            confusion_matrices.append(confusion_matrix(y_test, y_pred))

        mean_confusion_matrix = np.mean(confusion_matrices, axis=0)
        normalized_mean_confusion_matrix = mean_confusion_matrix / mean_confusion_matrix.sum(axis=1, keepdims=True)

        model_results[model_name] = {
            "accuracy": np.mean(accuracies),
            "f1_score": np.mean(f1_scores),
            "precision": np.mean(precisions),
            "recall": np.mean(recalls),
            "pr_value": np.mean(pr_values),
            "roc_auc": np.mean(roc_aucs),
            "training_time": np.mean(times),
            "mean_tpr": np.mean(all_fprs, axis=0),
            "mean_precision": np.mean(all_precisions, axis=0),
            "mean_confusion_matrix": normalized_mean_confusion_matrix
        }

        print(f"{model_name} - Avg Accuracy: {model_results[model_name]['accuracy']:.4f}")
        print(f"{model_name} - Avg F1 Score: {model_results[model_name]['f1_score']:.4f}")
        print(f"{model_name} - Avg Precision: {model_results[model_name]['precision']:.4f}")
        print(f"{model_name} - Avg Recall: {model_results[model_name]['recall']:.4f}")
        print(f"{model_name} - Avg PR Value (AP): {model_results[model_name]['pr_value']:.4f}")
        print(f"{model_name} - Avg ROC AUC: {model_results[model_name]['roc_auc']:.4f}")
        print(f"{model_name} - Avg Training Time: {model_results[model_name]['training_time']:.4f}s")

    sys.stdout.close()

sys.stdout = sys.__stdout__
