import torch
from torch import nn


def evaluate_model(model: nn.Module,
                   data_loader,
                   criterion,
                   device: str = "cpu"):

    model.to(device)
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    avg_loss = total_loss / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    print(f"[EVAL] loss={avg_loss:.4f}, acc={acc:.4f}")
    return avg_loss, acc
