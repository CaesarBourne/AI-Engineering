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
    random_state=42
)

df  =  pd.DataFrame(X, columns=[
                      "amount",
                      "transaction_velocity",
                      "failed_attempts",
                      "account_age",
                      "distance",
                      "night_activity"
                  ])

X_train, X_test, y_train, y_test = df.tran_test_split([
    X, y, test_size=0,2, random_state-42, stratify=y])