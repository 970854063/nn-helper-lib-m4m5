import torch
from torch import nn
from torch.nn import functional as F


def train_model(model: nn.Module,
                data_loader,
                criterion,
                optimizer,
                device: str = "cpu",
                epochs: int = 5):

    model.to(device)
    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg = total_loss / len(data_loader.dataset)
        print(f"[CLS] Epoch {ep}/{epochs}  loss={avg:.4f}")
    return model


def vae_loss_fn(recon_x, x, mu, logvar, reduction="sum"):

    # recon: sum over all pixels & batch
    recon = F.binary_cross_entropy(recon_x, x, reduction=reduction)
    # KL: -0.5 * sum(1 + logσ^2 - μ^2 - σ^2)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    loss = recon + kld
    # 按 batch_size 归一，返回 mean loss
    if reduction == "sum":
        loss = loss / x.size(0)
    return loss

def train_vae_model(model: nn.Module,
                    data_loader,
                    optimizer,
                    device: str = "cpu",
                    epochs: int = 5):

    model.to(device)
    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for x, _ in data_loader:  
            x = x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss = vae_loss_fn(recon, x, mu, logvar, reduction="sum")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg = total_loss / len(data_loader.dataset)
        print(f"[VAE] Epoch {ep}/{epochs}  loss={avg:.4f}")
    return model
