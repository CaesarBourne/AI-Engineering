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
y_train_sensor =  torch.tensor(
    y_train,
    dtype=torch.float32
).reshape(-1,1)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)
y_test_tensor  =  torch.tensor(
    y_test,
    dtype=torch.float32
).reshape(-1,1)

#create batches
dataset = TensorDataset(
    X_train_tensor,
    y_train_sensor
)

train_loader = Dataloader(
    dataset,
    batch_size=64,
    shuffle=True
)

# Build the neural network

class FraudDetectionModel(nn.Module):

    def __init__(self)
        super().__init__()
        self.network = nn.Sequential(
             nn.Linear(6, 32),
             nn.ReLU(),
    
             nn.Linear(32,10),
             nn.ReLU(),
    
             nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# configure loss and optimizer
model = FraudDetectionModel()

num_positive = ()