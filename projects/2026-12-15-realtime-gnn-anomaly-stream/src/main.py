import numpy as np
from typing import List, Dict, Tuple

class StreamGraph:
    def __init__(self, node_dim: int = 16):
        self.node_dim = node_dim
        self.node_features: Dict[int, np.ndarray] = {}
        self.adjacency: Dict[int, set] = {}

    def add_edge(self, u: int, v: int, feature: np.ndarray) -> None:
        if u not in self.node_features:
            self.node_features[u] = np.random.normal(0, 0.1, self.node_dim)
        if v not in self.node_features:
            self.node_features[v] = np.random.normal(0, 0.1, self.node_dim)
            
        if u not in self.adjacency:
            self.adjacency[u] = set()
        if v not in self.adjacency:
            self.adjacency[v] = set()
            
        self.adjacency[u].add(v)
        self.adjacency[v].add(u)

class StreamingGNNAnomalyDetector:
    def __init__(self, node_dim: int = 16, threshold_factor: float = 2.5):
        self.node_dim = node_dim
        self.threshold_factor = threshold_factor
        self.baseline_scores: List[float] = []

    def compute_message(self, graph: StreamGraph, node_id: int) -> np.ndarray:
        neighbors = graph.adjacency.get(node_id, set())
        if not neighbors:
            return np.zeros(self.node_dim)
        neighbor_feats = np.array([graph.node_features[n] for n in neighbors])
        return np.mean(neighbor_feats, axis=0)

    def score_edge(self, graph: StreamGraph, u: int, v: int, edge_feat: np.ndarray) -> float:
        msg_u = self.compute_message(graph, u)
        msg_v = self.compute_message(graph, v)
        
        # Interaction discrepancy metric
        interaction_vector = np.concatenate([msg_u, msg_v, edge_feat])
        score = float(np.linalg.norm(interaction_vector))
        return score

    def evaluate_stream(self, graph: StreamGraph, stream: List[Tuple[int, int, np.ndarray]]) -> List[Dict[str, any]]:
        results = []
        for u, v, feat in stream:
            score = self.score_edge(graph, u, v, feat)
            self.baseline_scores.append(score)
            
            mean_score = np.mean(self.baseline_scores)
            std_score = np.std(self.baseline_scores) if len(self.baseline_scores) > 1 else 1.0
            
            is_anomaly = score > (mean_score + self.threshold_factor * std_score)
            
            graph.add_edge(u, v, feat)
            results.append({
                "edge": (u, v),
                "score": score,
                "is_anomaly": is_anomaly
            })
        return results

if __name__ == "__main__":
    print("Initializing Real-Time Graph Neural Network Anomaly Detection Stream...")
    graph = StreamGraph(node_dim=8)
    detector = StreamingGNNAnomalyDetector(node_dim=8, threshold_factor=2.0)
    
    # Generate a stream of normal interactions followed by an anomaly
    np.random.seed(42)
    stream_data = []
    for _ in range(50):
        u = np.randint(0, 5)
        v = np.randint(5, 10)
        feat = np.random.normal(0, 0.5, 8)
        stream_data.append((u, v, feat))
        
    # Inject distinct anomaly
    stream_data.append((99, 100, np.ones(8) * 10.0))
    
    detections = detector.evaluate_stream(graph, stream_data)
    for idx, res in enumerate(detections):
        print(f"Step {idx}: Edge {res['edge']} | Score: {res['score']:.4f} | Anomaly: {res['is_anomaly']}")
