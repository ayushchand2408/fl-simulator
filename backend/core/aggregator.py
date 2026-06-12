# backend/core/aggregator.py
import copy
import torch

def fedavg(global_weights, client_updates):
    """
    global_weights: current global state_dict (used for shape/keys reference)
    client_updates: list of (state_dict, num_samples) from each participating client

    Returns: new global state_dict
    """
    total_samples = sum(n for _, n in client_updates)
    new_weights = copy.deepcopy(global_weights)

    for key in new_weights.keys():
        # weighted sum across clients
        weighted_sum = torch.zeros_like(global_weights[key], dtype=torch.float32)
        for state_dict, n in client_updates:
            weight = n / total_samples
            weighted_sum += state_dict[key].float() * weight
        new_weights[key] = weighted_sum

    return new_weights

def evaluate(model, test_loader, device="cpu"):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            output = model(X)
            loss = criterion(output, y)
            total_loss += loss.item() * X.size(0)
            correct += (output.argmax(dim=1) == y).sum().item()
            total += X.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total
    }