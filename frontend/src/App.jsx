import { useState, useRef } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, CartesianGrid, ResponsiveContainer } from "recharts";

export default function App() {
  const [config, setConfig] = useState({
    num_clients: 5,
    num_rounds: 10,
    local_epochs: 1,
    lr: 0.01,
    alpha: 0.5,
  });
  const [rounds, setRounds] = useState([]);
  const [status, setStatus] = useState("idle"); // idle | running | complete | error
  const ws = useRef(null);

  const startSimulation = () => {
    setRounds([]);
    setStatus("running");

    ws.current = new WebSocket("ws://localhost:8000/ws/simulate");

    ws.current.onopen = () => {
      ws.current.send(JSON.stringify(config));
    };

    ws.current.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.status === "complete") {
        setStatus("complete");
        ws.current.close();
        return;
      }
      if (data.error) {
        setStatus("error");
        console.error(data.error);
        ws.current.close();
        return;
      }

      setRounds((prev) => [...prev, data]);
    };

    ws.current.onerror = () => setStatus("error");
  };

  const handleChange = (key) => (e) => {
    const value = e.target.type === "number" ? Number(e.target.value) : e.target.value;
    setConfig((prev) => ({ ...prev, [key]: value }));
  };

  return (
    <div style={{ display: "flex", gap: 24, padding: 24, fontFamily: "sans-serif" }}>
      {/* Config panel */}
      <div style={{ width: 260, display: "flex", flexDirection: "column", gap: 12 }}>
        <h2>Configuration</h2>

        <label>
          Number of clients
          <input type="number" value={config.num_clients} onChange={handleChange("num_clients")} min={1} max={20} />
        </label>

        <label>
          Number of rounds
          <input type="number" value={config.num_rounds} onChange={handleChange("num_rounds")} min={1} max={50} />
        </label>

        <label>
          Local epochs
          <input type="number" value={config.local_epochs} onChange={handleChange("local_epochs")} min={1} max={10} />
        </label>

        <label>
          Learning rate
          <input type="number" step="0.001" value={config.lr} onChange={handleChange("lr")} />
        </label>

        <label>
          Alpha (non-IID-ness)
          <input type="number" step="0.1" value={config.alpha} onChange={handleChange("alpha")} min={0.01} max={100} />
          <div style={{ fontSize: 12, color: "#666" }}>Lower = more heterogeneous</div>
        </label>

        <button onClick={startSimulation} disabled={status === "running"}>
          {status === "running" ? "Running..." : "Run simulation"}
        </button>

        <div>Status: {status}</div>
      </div>

      {/* Chart */}
      <div style={{ flex: 1, height: 400 }}>
        <h2>Convergence</h2>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rounds}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="round" label={{ value: "Round", position: "insideBottom", offset: -5 }} />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="loss" stroke="#534AB7" name="Loss" dot={false} />
            <Line type="monotone" dataKey="accuracy" stroke="#1D9E75" name="Accuracy" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}