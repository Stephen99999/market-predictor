import torch
import torch.nn as nn
import torch.optim as optim
import os
from models.hybrid_dl import HybridModel
from features.build_features import build_feature_matrix
from config import TRAIN_SPLIT

# ============================
# 1. SETUP & DATA LOADING
# ============================
print("Building feature matrix...")
df = build_feature_matrix()

# Prepare Data
# X: Features (All rows except the last one, as we can't target next day for it)
# y: Target (Return shifted by -1, aligned with X)
features = df.values[:-1]
target = df["return"].shift(-1).dropna().values

# Check alignment
assert len(features) == len(target), "Feature and Target lengths mismatch!"

# Convert to Tensors
X = torch.tensor(features, dtype=torch.float32)
y = torch.tensor(target, dtype=torch.float32)

# Train/Validation Split using TRAIN_SPLIT from config
split_idx = int(len(X) * TRAIN_SPLIT)

X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]

print(f"Data Split: {len(X_train)} Training | {len(X_val)} Validation")

# ============================
# 2. MODEL INITIALIZATION
# ============================
model = HybridModel(X.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# ============================
# 3. TRAINING LOOP
# ============================
print("\n--- Starting Training ---")
model.train()  # Set mode to train

epochs = 50
for epoch in range(epochs):
    optimizer.zero_grad()

    # Forward pass (Add batch dimension: 1 x Seq x Features)
    pred, _ = model(X_train.unsqueeze(0))

    # Squeeze output to match y_train shape
    loss = loss_fn(pred.squeeze(), y_train)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {loss.item():.6f}")

# ============================
# 4. EVALUATION (On Validation Set)
# ============================
print("\n--- Starting Evaluation ---")
model.eval()  # Set mode to evaluate (disables dropout, etc.)

with torch.no_grad():
    # Predict on Validation Data
    val_pred, _ = model(X_val.unsqueeze(0))
    val_pred = val_pred.squeeze()

    # Calculate Metrics
    mse = loss_fn(val_pred, y_val).item()
    mae = torch.mean(torch.abs(val_pred - y_val)).item()

    # Directional Accuracy: Do the signs (+/-) match?
    # We compare the sign of the prediction vs the sign of the actual return
    correct_direction = (torch.sign(val_pred) == torch.sign(y_val)).float().mean().item()

print(f"Validation MSE: {mse:.6f}")
print(f"Validation MAE: {mae:.6f}")
print(f"Directional Accuracy: {correct_direction * 100:.2f}%")

# ============================
# 5. SAVE MODEL & RESULTS
# ============================
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)
model_path = os.path.join(save_dir, "hybrid_model.pth")
metrics_path = os.path.join(save_dir, "last_metrics.txt")

# Save Weights
torch.save(model.state_dict(), model_path)
print(f"\n✅ Model saved to: {model_path}")

# Save Metrics to text file
with open(metrics_path, "w") as f:
    f.write(f"MSE: {mse:.6f}\n")
    f.write(f"MAE: {mae:.6f}\n")
    f.write(f"Directional Accuracy: {correct_direction * 100:.2f}%\n")
print(f"✅ Metrics saved to: {metrics_path}")