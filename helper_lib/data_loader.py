import torch
from torchvision import datasets, transforms

def get_data_loader(data_dir: str,
                    batch_size: int = 32,
                    train: bool = True,
                    num_workers: int = 2,
                    grayscale: bool = True,
                    img_size: int = 28):

    tfs = []
    if grayscale:
        tfs.append(transforms.Grayscale(num_output_channels=1))
    tfs.extend([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
               transforms.Normalize(mean=[0.1307] if grayscale else [0.485, 0.456, 0.406],
                             std=[0.3081] if grayscale else [0.229, 0.224, 0.225]),
    ])
    transform = transforms.Compose(tfs)

    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True
    )
    return loader
