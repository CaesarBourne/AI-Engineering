from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import pandas as pd

X, y = make_classification(
    n_samples=5000,
    n_features=6,
    n_redundant=1,
    n_informative=5,
    weights=[0.97, 0.03],
    random_state=42
)

models = {
    "Logistic Regression" : Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        max_depth=8,
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )
}

results = []
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    tn, fp, fn, tp =  confusion_matrix(y_test, predictions, labels=[0,1]).ravel()
    results.append({"Model": name, 
                   "Precision": precision_score( 
                       y_test, predictions, zero_division=0),
                   "Recall": recall_score(
                       y_test, predictions, zero_division=0),
                   "F1": f1_score(y_test, predictions, zero_division=0),
                   "False Positives": fp,
                   "False Negatives": fn,
                   "True Positives": tp,
                   "True Negatives": tn,
                   "False positives Rate" : (
                       fp/(fp+ tn) if (fp + tn) > 0 else 0
                   )
                   
                  })
results_df =  pd.DataFrame(results)

print(results_df.to_string(index=False))

print("\n Model detecting the most fraud")
print(results_df.loc[results_df["Recall"].idxmax(), "Model" ])

print("\n Model proiducing the most false alarams")
print(results_df.loc[results_df["False Positives"].idxmax(), "Model" ])
