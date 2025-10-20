"""
train_cnn.py
-------------------------------------
Train a simple CNN image classifier using the helper_lib.
Two modes:
1) --use_mnist: download MNIST automatically (no ImageFolder needed)
2) default: use ImageFolder at data/train and data/test
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from helper_lib import (
    get_data_loader, get_model, train_model, evaluate_model,
    save_model, set_seed
)
from torchvision import datasets, transforms

def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN image classifier.")
    parser.add_argument("--train_dir", type=str, default="data/train", help="Path to training data (ImageFolder).")
    parser.add_argument("--test_dir",  type=str, default="data/test",  help="Path to test data (ImageFolder).")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--epochs",     type=int, default=5,  help="Number of epochs.")
    parser.add_argument("--lr",         type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--img_size",   type=int, default=28, help="Resize target if using ImageFolder.")
    parser.add_argument("--out",        type=str, default="cnn_model.pth", help="Output weights path.")
    parser.add_argument("--use_mnist",  action="store_true", help="Use torchvision MNIST (auto-download).")
    return parser.parse_args()

def build_mnist_loaders(batch_size: int):
    """Return train/test DataLoaders for MNIST (1x28x28, grayscale)."""
    tfm = transforms.ToTensor()  # keep simple for MNIST
    train_ds = datasets.MNIST("data", train=True, download=True, transform=tfm)
    test_ds  = datasets.MNIST("data", train=False, download=True, transform=tfm)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=batch_size, shuffle=False)
    class_names = [str(i) for i in range(10)]
    in_channels = 1
    return train_loader, test_loader, class_names, in_channels

def build_imagefolder_loaders(train_dir: str, test_dir: str, batch_size: int, img_size: int):
    """Return train/test DataLoaders using our helper_lib ImageFolder pipeline."""
    # grayscale=True to match our SimpleCNN default (1 channel); change to False if RGB
    train_loader = get_data_loader(train_dir, batch_size=batch_size, train=True,  grayscale=True, img_size=img_size)
    test_loader  = get_data_loader(test_dir,  batch_size=batch_size, train=False, grayscale=True, img_size=img_size)
    # infer class names from ImageFolder
    class_names = getattr(train_loader.dataset, "classes", None)
    if not class_names:
        raise ValueError("No classes found under ImageFolder. Ensure data/train/<class>/ and data/test/<class>/ exist.")
    in_channels = 1
    return train_loader, test_loader, class_names, in_channels

def main():
    args = parse_args()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Choose data source
    if args.use_mnist:
        train_loader, test_loader, class_names, in_channels = build_mnist_loaders(args.batch_size)
    else:
        train_loader, test_loader, class_names, in_channels = build_imagefolder_loaders(
            args.train_dir, args.test_dir, args.batch_size, args.img_size
        )

    num_classes = len(class_names)

    # Model / loss / optimizer
    model = get_model("cnn", num_classes=num_classes, in_channels=in_channels)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Train
    model = train_model(model, train_loader, criterion, optimizer, device=device, epochs=args.epochs)

    # Evaluate
    evaluate_model(model, test_loader, criterion, device=device)

    # Save
    save_model(model, args.out)
    print(f"✅ Model saved to: {args.out}")
    print(f"✅ Detected classes: {class_names}")

if __name__ == "__main__":
    main()
