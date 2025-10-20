import torch
import torch.nn as nn
import torch.nn.functional as F



class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)   # (B,16,28,28)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)            # (B,32,14,14)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))  # 14 -> 7
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class FCNN(nn.Module):
    def __init__(self, num_classes: int = 10, in_dim: int = 28 * 28):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):

        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        return self.fc(x)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16, in_channels: int = 1):
        super().__init__()
        self.latent_dim = latent_dim
        # Encoder: 28x28 -> 14x14 -> 7x7
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),  # 28 -> 14
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),           # 14 -> 7
            nn.ReLU(inplace=True),
        )
        self.enc_out_dim = 32 * 7 * 7
        self.mu = nn.Linear(self.enc_out_dim, latent_dim)
        self.logvar = nn.Linear(self.enc_out_dim, latent_dim)

        # Decoder
        self.dec_fc = nn.Linear(latent_dim, self.enc_out_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # 7 -> 14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, in_channels, 3, stride=2, padding=1, output_padding=1),  # 14 -> 28
            nn.Sigmoid() 
        )

    def encode(self, x):
        h = self.enc(x).view(x.size(0), -1)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.dec_fc(z).view(-1, 32, 7, 7)
        x_hat = self.dec(h)
        return x_hat

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def get_model(model_name: str, **kwargs) -> nn.Module:

    name = model_name.lower()
    if name == "cnn":
        return SimpleCNN(**kwargs)
    if name == "fcnn":
        return FCNN(**kwargs)
    if name == "vae":
        return VAE(**kwargs)
    raise ValueError(f"Unknown model_name: {model_name}")
