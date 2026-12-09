import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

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