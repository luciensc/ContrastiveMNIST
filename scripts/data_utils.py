"""Dataset handling and augmentation utilities for contrastive MNIST experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


class ContrastivePairDataset(Dataset):
    """Returns two augmented views of the same image alongside its label."""

    def __init__(self, base_dataset: Dataset, transform: transforms.Compose) -> None:
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[idx]
        view_one = self.transform(image)
        view_two = self.transform(image)
        return view_one, view_two, label


class SingleViewDataset(Dataset):
    """Applies a single transform to each sample, used for evaluation."""

    def __init__(self, base_dataset: Dataset, transform: transforms.Compose) -> None:
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[idx]
        return self.transform(image), label


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Construct the training augmentation and evaluation transforms."""

    augmentation = transforms.Compose(
        [
            transforms.RandomResizedCrop(size=28, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
            # transforms.RandomApply([transforms.ColorJitter(brightness=0.5, contrast=0.5)], p=0.7),
            # transforms.RandomAffine(
            #     degrees=25,
            #     translate=(0.2, 0.2),
            #     shear=15,
            #     fill=0,
            # ),
            # transforms.RandomApply([transforms.RandomPerspective(distortion_scale=0.5)], p=0.5),
            # transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
            transforms.ToTensor(),
            # transforms.RandomErasing(p=0.6, scale=(0.02, 0.05), ratio=(0.5,1,5 ), value=0.0),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    evaluate = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    return augmentation, evaluate


def prepare_datasets(data_dir: Path) -> Tuple[datasets.MNIST, datasets.MNIST]:
    """Download (if needed) and return the MNIST train/test splits."""

    train_base = datasets.MNIST(root=str(data_dir), train=True, download=True)
    test_base = datasets.MNIST(root=str(data_dir), train=False, download=True)
    return train_base, test_base


def build_dataloaders(
    train_dataset: Dataset,
    eval_train_dataset: Dataset,
    eval_test_dataset: Dataset,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create the train and evaluation dataloaders with common settings."""

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    eval_train_loader = DataLoader(
        eval_train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    eval_test_loader = DataLoader(
        eval_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, eval_train_loader, eval_test_loader


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Undo the default normalization, mapping tensors back to [0, 1]."""

    return images * 0.5 + 0.5


def plot_augmentations(
    base_dataset: Dataset,
    transform: transforms.Compose,
    output_path: Optional[Path],
    num_examples: int = 10,
    num_views: int = 10,
) -> None:
    """Visualise multiple augmented views per sample and save the figure."""

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(num_examples, num_views + 1, figsize=(1.8 * (num_views + 1), 2.1 * num_examples))
    axes = np.atleast_2d(axes)

    for row in range(num_examples):
        image, label = base_dataset[row]
        original_np = np.array(image)

        axes[row, 0].imshow(original_np, cmap="gray")
        axes[row, 0].set_title(f"label {label}")
        axes[row, 0].axis("off")

        for col in range(1, num_views + 1):
            augmented = transform(image)
            aug_np = denormalize(augmented).squeeze(0).numpy()
            axes[row, col].imshow(np.clip(aug_np, 0.0, 1.0), cmap="gray")
            axes[row, col].set_title(f"aug {col}")
            axes[row, col].axis("off")

    fig.suptitle("Augmentation samples")
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)


def maybe_subset(dataset: Dataset, max_samples: int) -> Dataset:
    """Optionally down-sample a dataset to the requested size."""

    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    indices = torch.randperm(len(dataset))[:max_samples]
    return Subset(dataset, indices.tolist())


if __name__ == "__main__":
    data_dir = Path("./data")
    output_path: Optional[Path] = None
    num_examples = 10
    num_views = 10
    train_subset = 1_000

    augmentation_transform, _ = build_transforms()
    train_base, test_base = prepare_datasets(data_dir)

    train_base = maybe_subset(train_base, train_subset)

    plot_augmentations(
        base_dataset=train_base,
        transform=augmentation_transform,
        output_path=output_path,
        num_examples=num_examples,
        num_views=num_views,
    )

    num_train = len(train_base)
    num_test = len(test_base)
    total = num_train + num_test
    sample, _ = train_base[0]
    feature_shape = np.array(sample).shape
    feature_length = int(np.prod(feature_shape))

    print("\nMNIST dataset stats:")
    print(f"  train samples: {num_train}")
    print(f"  test samples:  {num_test}")
    print(f"  total samples: {total}")
    print(f"  feature shape: {feature_shape}")
    print(f"  flattened dim: {feature_length}")
