import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import classification_report, confusion_matrix

X, y  =  make_classification(
    n_samples=5000,
    n_redundant=1,
    n_features=6,
    n_informative=5,
    random_state=42,
    weights=[0.97,0.03]
)

standardscaler  =  StandardScaler()

X_train, X_test, y_train, y_test =  train_test_split(
                 X,
                 y,
                random_state=42,
                test_size=0.2,
                stratify=y,
                )
X_train =  scaler.fit_transtorm(X_train )
X_test =  scaler.transform(X_test)

#convert data to pytorch sensors
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.flat32
)