# backend/core/data_partitioner.py
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms

def load_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    return train, test

def dirichlet_split(dataset, n_clients: int, alpha: float, seed: int = 42):
    """
    alpha -> infinity: each client gets an IID sample
    alpha -> 0: each client gets data from ~1 class only
    """
    np.random.seed(seed)
    labels = np.array(dataset.targets)
    n_classes = len(np.unique(labels))

    client_indices = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)

        proportions = np.random.dirichlet([alpha] * n_clients)
        # convert proportions to actual split points
        split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        splits = np.split(class_idx, split_points)

        for i, split in enumerate(splits):
            client_indices[i].extend(split.tolist())

    return client_indices

def build_client_loaders(dataset, client_indices, batch_size=32):
    return [
        DataLoader(Subset(dataset, idxs), batch_size=batch_size, shuffle=True)
        for idxs in client_indices
    ]