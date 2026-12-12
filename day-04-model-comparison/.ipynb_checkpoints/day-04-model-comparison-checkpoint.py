from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics impor (
    accuracy_score,
    precision_score
    recall_score,
    f1_score,
    confusion_matrix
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

    "Random Forest" : RandomForestClassifier(
        max_depth=8,
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )
}