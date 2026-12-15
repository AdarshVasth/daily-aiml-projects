import numpy as np
from src.main import StreamGraph, StreamingGNNAnomalyDetector

def:
    def test_stream_graph_initialization():
        graph = StreamGraph(node_dim=4)
        assert graph.node_dim == 4
        assert len(graph.node_features) == 0
        assert len(graph.adjacency) == 0

    def test_add_edge_creates_nodes():
        graph = StreamGraph(node_dim=4)
        feat = np.array([0.1, 0.2, 0.3, 0.4])
        graph.add_edge(1, 2, feat)
        assert 1 in graph.node_features
        assert 2 in graph.node_features
        assert 2 in graph.adjacency[1]
        assert 1 in graph.adjacency[2]

    def test_detector_flags_outlier():
        graph = StreamGraph(node_dim=4)
        detector = StreamingGNNAnomalyDetector(node_dim=4, threshold_factor=1.5)
        
        # Warmup baseline
        stream = []
        for i in range(10):
            stream.append((i, i+1, np.zeros(4)))
            
        # Anomalous edge
        stream.append((100, 101, np.ones(4) * 50.0))
        
        results = detector.evaluate_stream(graph, stream)
        assert results[-1]["is_anomaly"] is True
