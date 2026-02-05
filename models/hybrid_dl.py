import torch
import torch.nn as nn

class HybridModel(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(feature_dim, 64, 3),
            nn.ReLU(),
            nn.Conv1d(64, 128, 5),
            nn.ReLU()
        )

        self.gru = nn.GRU(128, 128, batch_first=True)

        self.return_head = nn.Linear(128, 1)
        self.direction_head = nn.Linear(128, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        _, h = self.gru(x)
        h = h.squeeze(0)

        return (
            self.return_head(h),
            torch.sigmoid(self.direction_head(h))
        )
