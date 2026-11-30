"""Small CNN for 32x32 (or 45x45) symbol images. Default Phase 3 model."""
import torch
from torch import nn


class SymbolCNN(nn.Module):
    def __init__(self, n_classes, in_size=32, dropout=0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        side = in_size // 8
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(128 * side * side, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def train_one_epoch(model, loader, optimizer, device, loss_fn=nn.CrossEntropyLoss()):
    model.train()
    total = correct = loss_sum = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


@torch.no_grad()
def predict(model, loader, device):
    """Return (probabilities, true targets) as numpy arrays."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()
