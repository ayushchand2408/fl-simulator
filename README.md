# FL Simulator

A federated learning simulation dashboard. Configure non-IID data distributions,
client dropout, FedAvg/FedProx aggregation, and watch global model convergence
live as it trains across multiple virtual clients — without any client sharing
raw data.

## Structure
- `backend/` — FastAPI + PyTorch simulation core, streams round results over WebSocket
- `frontend/` — React + Recharts live dashboard

## Status
🚧 In development