```python
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import classification_report, confusion_matrix


# Generate the dataset
X, y = make_classification(
    n_samples=5000,
    n_redundant=1,
    n_features=6,
    n_informative=5,
    random_state=42,
    weights=[0.97, 0.03]
)


# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=42,
    test_size=0.2,
    stratify=y
)


# Standardize the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Convert data into PyTorch tensors
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
).reshape(-1, 1)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
).reshape(-1, 1)


# Create batches
dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)


# Build the neural network
class FraudDetectionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# Configure loss and optimizer
model = FraudDetectionModel()

num_positive = (y_train_tensor == 1).sum()
num_negative = (y_train_tensor == 0).sum()

pos_weight = num_negative / num_positive

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Train the model
epochs = 10

for epoch in range(epochs):

    # Set the model to training mode
    model.train()

    total_loss = 0

    for batch_X, batch_y in train_loader:

        # Forward propagation
        predictions = model(batch_X)

        # Calculate loss
        loss = criterion(predictions, batch_y)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Loss: {average_loss:.4f}"
    )


# Evaluate the model
model.eval()

# 1. Created the neural network.
# 2. Converted our data into PyTorch tensors.
# 3. Created the DataLoader.
# 4. Defined the loss function and optimizer.
# 5. Trained the model over 10 epochs.

with torch.no_grad():

    logits = model(X_test_tensor)

    probabilities = torch.sigmoid(logits)

    predictions = (probabilities >= 0.5).int()


# Convert predictions into a 1D NumPy array
y_pred = predictions.numpy().flatten()


# Evaluate performance
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```