import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocess import load_and_preprocess


BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(BASE_DIR, "..", "data", "customer_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")


os.makedirs(MODEL_DIR, exist_ok=True)


df = pd.read_csv(DATA_PATH)
print("\nDataset Preview:")
print(df.head())

print("\nClass Distribution:")
print(df["Purchase"].value_counts())


X, y, scaler, encoder = load_and_preprocess(DATA_PATH)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


lr = LogisticRegression(class_weight="balanced", max_iter=1000)
rf = RandomForestClassifier(class_weight="balanced", random_state=42)


lr.fit(X_train, y_train)
rf.fit(X_train, y_train)


lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)


def evaluate(name, y_test, y_pred):
    print(f"\n{name} Results:")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=1))
    print("Recall   :", recall_score(y_test, y_pred, zero_division=1))
    print("F1 Score :", f1_score(y_test, y_pred, zero_division=1))


evaluate("Logistic Regression", y_test, lr_pred)
evaluate("Random Forest", y_test, rf_pred)


rf_acc = accuracy_score(y_test, rf_pred)
lr_acc = accuracy_score(y_test, lr_pred)

best_model = rf if rf_acc >= lr_acc else lr
model_name = "Random Forest" if rf_acc >= lr_acc else "Logistic Regression"

print(f"\nBest Model Selected: {model_name}")


joblib.dump(best_model, os.path.join(MODEL_DIR, "purchase_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("\nModel and scaler saved successfully!")


if model_name == "Random Forest":
    importances = rf.feature_importances_
    features = ["Age", "Gender", "Income", "ProductPrice", "PreviousPurchases"]

    plt.figure()
    plt.barh(features, importances)
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.show()