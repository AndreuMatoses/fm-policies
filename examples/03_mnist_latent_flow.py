"""Latent flow matching on MNIST: train a VAE, then a DiT on its latents.

The flow model never sees pixels. Its data sampler encodes each batch of images with the frozen VAE.
Run: uv run examples/03_mnist_latent_flow.py [--vae-steps 5000] [--steps 10000]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from fm_policies.data.mnist import MNIST
from fm_policies.data.samplers import DataSampler
from fm_policies.models import DiTVectorField
from fm_policies.networks.vae import VAE
from fm_policies.simulators import EulerSimulator, VectorFieldODE
from fm_policies.trainers import FlowTrainer, Trainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem


class VAETrainer(Trainer):
    """A custom loss needs only `get_train_loss`. The base class does the rest."""

    def __init__(self, images: DataSampler):
        super().__init__()
        self.images = images

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        return self.model.loss(self.images.sample(batch_size)["x1"])


class LatentSampler(DataSampler):
    """Data sampler of the flow model: images go through the frozen VAE encoder."""

    def __init__(self, images: DataSampler, vae: VAE):
        super().__init__()
        self.images, self.vae = images, vae

    @torch.no_grad()
    def sample(self, num_samples: int) -> dict:
        batch = self.images.sample(num_samples)
        return {"x1": self.vae.encode(batch["x1"]), "y": batch["y"]}  # b 128 4 4, b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae-steps", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    mnist = MNIST().to(DEVICE)

    # 1. VAE: 1 x 32 x 32 images <-> 128 x 4 x 4 latents.
    vae = VAE(data_channels=1, hidden_channels=[16, 32, 64, 128], beta=10.0).to(DEVICE)
    trainer = VAETrainer(mnist)
    trainer.train(vae, num_steps=args.vae_steps, batch_size=64, lr=1e-3)
    vae = trainer.eval_model

    # 2. Flow matching on the latents. The DiT sees a latent as a 4 x 4 image with 128 channels.
    model = DiTVectorField(img_size=4, patch_size=1, channels=128, dim=256, depth=8, heads=8, num_classes=10)
    trainer = FlowTrainer(LatentSampler(mnist, vae), p_uncond=0.35, use_autocast=True)
    trainer.train(model.to(DEVICE), num_steps=args.steps, batch_size=256, lr=4e-4)
    model = trainer.eval_model

    # 3. Sample latents, then decode them to images.
    y = torch.arange(10, device=DEVICE).repeat_interleave(10)  # 100
    z0 = torch.randn(len(y), 128, 4, 4, device=DEVICE)
    ts = torch.linspace(0, 1, 101, device=DEVICE)
    z1 = EulerSimulator(VectorFieldODE(model, guidance_scale=3.0)).simulate(z0, ts, y=y)
    with torch.no_grad():
        show(vae.decode(z1), "Latent flow samples, guidance scale 3", "samples.jpg")
        plot_vae(vae, mnist.sample(10)["x1"])


@torch.no_grad()
def plot_vae(vae: VAE, x: torch.Tensor):
    """Reconstructions of 10 images, and a straight line between two latents."""
    show(torch.cat([x, vae.decode(vae.encode(x))]), "Images (top) and VAE reconstructions", "vae_reconstruction.jpg")
    z_a, z_b = vae.encode(x[:1]), vae.encode(x[1:2])
    mix = torch.linspace(0, 1, 10, device=x.device).view(-1, 1, 1, 1)
    show(vae.decode((1 - mix) * z_a + mix * z_b), "Interpolation between two latents", "latent_interpolation.jpg")


def show(images: torch.Tensor, title: str, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, len(images) // 10 + 1))
    plt.imshow(make_grid(images, nrow=10, normalize=True).permute(1, 2, 0).cpu())
    plt.title(title)
    plt.axis("off")
    plt.savefig(OUT_DIR / name, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Saved {OUT_DIR / name}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
