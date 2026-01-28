import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool


class GCNEncoder(nn.Module):
    """GCN for encoding subgraphs."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        # Output layer
        self.convs.append(GCNConv(hidden_dim, output_dim))
        self.layer_norms.append(nn.LayerNorm(output_dim))
        
    def forward(self, x, edge_index, batch):
        """
        Args:
            x: Node features (num_nodes, input_dim)
            edge_index: Edge indices (2, num_edges)
            batch: Batch assignment (num_nodes,)
        Returns:
            Graph embeddings (batch_size, output_dim)
        """
        for i, (conv, ln) in enumerate(zip(self.convs, self.layer_norms)):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = ln(x)
                x = F.relu(x)
                x = F.dropout(x, p=0.3, training=self.training)
        
        # Global pooling per graph
        return global_mean_pool(x, batch)


class TemporalRNN(nn.Module):
    """LSTM/GRU for processing temporal sequence of graph embeddings."""
    def __init__(self, input_dim, hidden_dim, num_layers=2, rnn_type='lstm'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()
        
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers, 
                              batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers,
                             batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim) - sequence of graph embeddings
        Returns:
            (batch, hidden_dim) - final hidden state
        """
        if self.rnn_type == 'lstm':
            output, (h_n, c_n) = self.rnn(x)
            # Use last hidden state from last layer
            return h_n[-1]
        else:  # GRU
            output, h_n = self.rnn(x)
            return h_n[-1]