import torch
import torch.nn.functional as F

from fm_policies.data.samplers import DataSampler


class MNIST(DataSampler):
    """MNIST digits, resized to 32 x 32 and standardized. Needs torchvision (`examples` extra).

    Batch: "x1": b 1 32 32, "y": b.
    """

    def __init__(self, root: str = "./data"):
        super().__init__()
        from torchvision import datasets

        dataset = datasets.MNIST(root=root, train=True, download=True)
        images = F.interpolate(dataset.data[:, None].float() / 255, size=32, mode="bilinear")  # N 1 32 32
        self.num_classes = 10
        self._buffer("images", (images - images.mean()) / images.std())
        self._buffer("labels", dataset.targets)

    def sample(self, num_samples: int) -> dict:
        idx = torch.randint(0, len(self.images), (num_samples,), device=self.images.device)
        return {"x1": self.images[idx], "y": self.labels[idx]}
