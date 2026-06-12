# backend/core/client.py
import torch
import torch.nn as nn
import copy

class FLClient:
    def __init__(self, client_id, data_loader, model_fn, device="cpu"):
        self.id = client_id
        self.loader = data_loader
        self.model_fn = model_fn
        self.device = device

    def local_train(self, global_weights, epochs=1, lr=0.01, mu=0.0):
        """
        global_weights: state_dict from the server's current global model
        epochs: number of local passes over this client's data
        lr: learning rate for local SGD
        mu: FedProx proximal term coefficient (0 = plain FedAvg)

        Returns: (updated_state_dict, num_samples)
        """
        model = self.model_fn().to(self.device)
        model.load_state_dict(global_weights)
        model.train()

        # snapshot of global weights, needed for FedProx penalty
        global_model = self.model_fn().to(self.device)
        global_model.load_state_dict(global_weights)
        for p in global_model.parameters():
            p.requires_grad = False

        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for _ in range(epochs):
            for X, y in self.loader:
                X, y = X.to(self.device), y.to(self.device)

                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)

                if mu > 0:
                    prox_term = 0.0
                    for p, gp in zip(model.parameters(), global_model.parameters()):
                        prox_term += (p - gp).pow(2).sum()
                    loss += (mu / 2) * prox_term

                loss.backward()
                optimizer.step()

        return model.state_dict(), len(self.loader.dataset)