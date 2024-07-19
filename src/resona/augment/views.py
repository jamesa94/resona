"""Two-view generator for contrastive / BYOL training.

Wraps a list of stochastic spectrogram augmentations and produces two
independently augmented views of every input, which is exactly the interface the
contrastive and BYOL models expect.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from .crop import RandomResizeCrop
from .noise import GaussianNoise
from .spec_augment import SpecAugment


class Compose(nn.Module):
    """Apply a sequence of augmentation modules in order."""

    def __init__(self, transforms: Sequence[nn.Module]) -> None:
        super().__init__()
        self.transforms = nn.ModuleList(transforms)

    def forward(self, spec: Tensor) -> Tensor:
        for transform in self.transforms:
            spec = transform(spec)
        return spec


class TwoView(nn.Module):
    """Produce two augmented views of a spectrogram batch."""

    def __init__(self, transform: nn.Module | None = None) -> None:
        super().__init__()
        self.transform = transform or Compose(
            [RandomResizeCrop(), SpecAugment(), GaussianNoise(0.05)]
        )

    def forward(self, spec: Tensor) -> tuple[Tensor, Tensor]:
        return self.transform(spec), self.transform(spec)
