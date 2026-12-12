import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

X, y = make_classification(
    n_samples=5000,
    n_features=6,
    n_informative=5,
    n_redundant=1,
    weights=[0.97,0.03],
    random_state =42
)

print(X.shape)
print(y.shape)

df = pd.DataFrame(X, 
                  columns=[
                      "amount",
                      "transaction_velocity",
                      "failed_attempts",
                      "account_age",
                      "distance",
                      "night_activity"
                  ]
)

df["fraud"] = y

print("\n head")
print(df.head())
print("\n value counts")

print(df["fraud"].value_counts())
#seprate features an labels

X= df.drop(columns=["fraud"])
y= df["fraud"]

# Split the data set

X_train, X_test, y_train, y_test = train_test_split(
      X,
      y,
      test_size=0.2,
      random_state=42,
      stratify=y
  )

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
print("\n x test data")
print(X_test)
#make predictions
print("\n predictions")

predictions =  model.predict(X_test)

print(predictions[:20])

print("\n probability predicitons")
probabilities = model.predict_proba(X_test)
print(probabilities[:5])

print("Accuracy : ", accuracy_score(y_test, predictions))

print("\n Confusion matrix: ")
print(confusion_matrix(y_test, predictions))

print("\n Classification Report: ")
print(classification_report(y_test, predictions))

# discover groups

customers =  np.array([
    [1000, 2],
    [1200, 3],
    [1500, 2],
    [50000, 20],
    [55000, 18],
    [60000, 22]
])

kmeans  = KMeans(n_clusters=2,
                random_state=42,
                n_init="auto"
                )

clusters = kmeans.fit_predict(customers)

print("\n Clusters: ")
print(clusters)

# excercise
