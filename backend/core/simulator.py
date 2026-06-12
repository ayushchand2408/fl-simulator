# backend/core/simulator.py
import asyncio
from torch.utils.data import DataLoader
from core.data_partitioner import load_mnist, dirichlet_split, build_client_loaders
from core.model import SimpleCNN
from core.client import FLClient
from core.aggregator import fedavg, evaluate

# Load once at module level — avoids re-downloading/reprocessing every run
_train, _test = load_mnist()
_test_loader = DataLoader(_test, batch_size=128)


async def run_simulation(config: dict, websocket):
    """
    config keys:
        num_clients: int
        num_rounds: int
        local_epochs: int
        lr: float
        alpha: float
    """
    n_clients = config["num_clients"]
    n_rounds = config["num_rounds"]
    local_epochs = config["local_epochs"]
    lr = config["lr"]
    alpha = config["alpha"]

    client_idx = dirichlet_split(_train, n_clients=n_clients, alpha=alpha)
    loaders = build_client_loaders(_train, client_idx, batch_size=32)
    clients = [FLClient(i, loaders[i], SimpleCNN) for i in range(n_clients)]

    global_model = SimpleCNN()
    global_weights = global_model.state_dict()

    for round_num in range(n_rounds):
        client_updates = []
        for client in clients:
            # run blocking training in a thread so the event loop stays responsive
            weights, n = await asyncio.to_thread(
                client.local_train, global_weights, local_epochs, lr
            )
            client_updates.append((weights, n))

        global_weights = fedavg(global_weights, client_updates)
        global_model.load_state_dict(global_weights)

        metrics = await asyncio.to_thread(evaluate, global_model, _test_loader)

        await websocket.send_json({
            "round": round_num + 1,
            "total_rounds": n_rounds,
            "loss": round(metrics["loss"], 4),
            "accuracy": round(metrics["accuracy"], 4),
            "num_clients": n_clients
        })

    await websocket.send_json({"status": "complete"})