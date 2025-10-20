import torch
import matplotlib.pyplot as plt


def generate_samples(model,
                     device: str = "cpu",
                     num_samples: int = 16,
                     figsize: int = 8):

    model.to(device)
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        imgs = model.decode(z).cpu()  # (N, C, H, W)

    nrow = int(num_samples ** 0.5)
    ncol = nrow if nrow * nrow == num_samples else (num_samples + nrow - 1) // nrow
    fig, axes = plt.subplots(nrow, ncol, figsize=(figsize, figsize))
    axes = axes if isinstance(axes, (list, tuple)) else [axes]
    idx = 0
    for i in range(nrow):
        for j in range(ncol):
            if idx >= num_samples:
                axes[i][j].axis('off')
                continue
            img = imgs[idx]
            if img.size(0) == 1:
                axes[i][j].imshow(img[0].numpy(), cmap='gray')
            else:
             
                axes[i][j].imshow(img.permute(1, 2, 0).numpy())
            axes[i][j].axis('off')
            idx += 1
    plt.tight_layout()
    plt.show()
