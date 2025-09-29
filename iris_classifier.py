# Iris Flower Classification using Machine Learning
# Author: Maanasa
# Internship Project - Verzeo (Machine Learning with Python)

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    # Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Logistic Regression
    log_model = LogisticRegression(max_iter=200)
    log_model.fit(X_train, y_train)
    y_pred_log = log_model.predict(X_test)

    print("🔹 Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
    print("Classification Report:\n", classification_report(y_test, y_pred_log))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
    print("-" * 50)

    # Decision Tree
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)
    print("🔹 Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))

    # KNN
    knn_model = KNeighborsClassifier(n_neighbors=3)
    knn_model.fit(X_train, y_train)
    y_pred_knn = knn_model.predict(X_test)
    print("🔹 KNN Accuracy:", accuracy_score(y_test, y_pred_knn))

if __name__ == "__main__":
    main()
