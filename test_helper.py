"""
test_helper.py
-------------------------------------
This script tests whether the helper_lib
module can be correctly imported and executed.

Includes:
✅ Module import test
✅ CNN forward pass test
✅ VAE forward pass test
"""

from helper_lib import get_model
import torch

print("✅ Successfully imported helper_lib module!")

# ------------------ Test CNN Model ------------------
try:
    # Create a simple CNN instance (10 classes)
    model = get_model("cnn", num_classes=10)

    # Dummy input tensor (batch_size=2, channels=1, height=28, width=28)
    x = torch.randn(2, 1, 28, 28)

    # Forward pass
    y = model(x)
    print("CNN output shape:", y.shape)

    # Validate output dimension
    if y.shape == torch.Size([2, 10]):
        print("✅ CNN forward pass successful!")
    else:
        print("⚠️ Unexpected CNN output shape!")
except Exception as e:
    print("❌ CNN test failed:", e)


# ------------------ Test VAE Model ------------------
try:
    # Create a VAE instance
    vae = get_model("vae", latent_dim=8)

    # Dummy input tensor (same 28×28 grayscale image)
    x = torch.randn(2, 1, 28, 28)

    # Forward pass
    recon, mu, logvar = vae(x)

    print("VAE output shape:", recon.shape)
    print("Mean vector shape:", mu.shape)
    print("Logvar vector shape:", logvar.shape)

    # Validate reconstruction output
    if recon.shape == torch.Size([2, 1, 28, 28]):
        print("✅ VAE forward pass successful!")
    else:
        print("⚠️ Unexpected VAE output shape!")
except Exception as e:
    print("❌ VAE test failed:", e)

