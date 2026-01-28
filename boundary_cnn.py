import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter


def build_subgraph(api_sequence):
    """
    Build a subgraph representation from an API sequence.
    
    Args:
        api_sequence: List or array of API IDs
    Returns:
        Dictionary with:
            - nodes: Counter of API types
            - edges: Counter of transitions (api_i -> api_j)
            - node_list: List of unique APIs
            - edge_list: List of (src, dst, weight) tuples
    """
    nodes = Counter(api_sequence)
    edges = Counter()
    
    # Count transitions
    for i in range(len(api_sequence) - 1):
        edge = (api_sequence[i], api_sequence[i+1])
        edges[edge] += 1
    
    # Convert to lists for easier processing
    node_list = list(nodes.items())
    edge_list = [(src, dst, count) for (src, dst), count in edges.items()]
    
    return {
        'nodes': nodes,
        'edges': edges,
        'node_list': node_list,
        'edge_list': edge_list,
        'num_nodes': len(nodes),
        'num_edges': len(edges)
    }


class BoundaryCNN(nn.Module):
    """
    CNN model to predict boundary scores for sequence segmentation.
    Uses multi-scale convolutions to capture patterns at different granularities.
    """
    def __init__(self, input_dim, hidden_dim=128, kernel_sizes=[3, 5, 7]):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_sizes = kernel_sizes
        
        # Multi-scale convolutional layers
        self.convs = nn.ModuleList([
            nn.Conv1d(input_dim, hidden_dim, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        
        # Batch normalization for each conv layer
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in kernel_sizes
        ])
        
        # Combine features from all scales
        self.combine = nn.Sequential(
            nn.Linear(hidden_dim * len(kernel_sizes), hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim) - embedded sequence
        Returns:
            scores: (batch, seq_len) - boundary scores per timestep
        """
        # Conv1d expects (batch, channels, length)
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        
        # Apply multi-scale convolutions
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            out = F.relu(bn(conv(x)))  # (batch, hidden_dim, seq_len)
            conv_outputs.append(out)
        
        # Concatenate along channel dimension
        combined = torch.cat(conv_outputs, dim=1)  # (batch, hidden_dim*n_scales, seq_len)
        combined = combined.transpose(1, 2)  # (batch, seq_len, hidden_dim*n_scales)
        
        # Predict boundary score for each timestep
        scores = self.combine(combined).squeeze(-1)  # (batch, seq_len)
        scores = torch.sigmoid(scores)  # Normalize to [0, 1]
        
        return scores
    

class SlidingWindowSegmenter:
    """
    Implements sliding window segmentation with learned boundary scores.
    """
    def __init__(self, window_length=64, stride=32, keep_ratio=0.4):
        self.window_length = window_length
        self.stride = stride
        self.keep_ratio = keep_ratio
        
    def create_windows(self, seq_length):
        """
        Create sliding windows over a sequence.
        
        Args:
            seq_length: Length of the sequence
        Returns:
            List of (start, end) tuples for each window
        """
        windows = []
        start = 0
        while start < seq_length:
            end = min(start + self.window_length, seq_length)
            if end - start >= self.window_length // 2:  # Keep windows with at least half size
                windows.append((start, end))
            start += self.stride
        return windows
    
    def aggregate_scores(self, boundary_scores, windows):
        """
        Aggregate boundary scores for each window.
        
        Args:
            boundary_scores: (seq_len,) tensor of boundary scores
            windows: List of (start, end) tuples
        Returns:
            Window scores as numpy array
        """
        window_scores = []
        for start, end in windows:
            # Use mean of boundary scores in the window
            window_score = boundary_scores[start:end].mean().item()
            window_scores.append(window_score)
        return np.array(window_scores)
    
    def select_windows(self, windows, window_scores):
        """
        Select top-k windows based on scores.
        
        Args:
            windows: List of (start, end) tuples
            window_scores: Array of scores for each window
        Returns:
            Selected windows (list of tuples)
        """
        k = max(1, int(len(windows) * self.keep_ratio))
        top_indices = np.argsort(window_scores)[-k:]
        selected = [windows[i] for i in sorted(top_indices)]
        return selected