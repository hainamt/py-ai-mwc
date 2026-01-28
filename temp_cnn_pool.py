import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Attention-based pooling for sequence aggregation."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        # Compute attention weights
        attn_weights = self.attention(x)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)  # Normalize over sequence
        
        # Weighted sum
        pooled = torch.sum(x * attn_weights, dim=1)  # (batch, hidden_dim)
        return pooled
    

class CNNTemporal(nn.Module):
    """
    CNN with dilated convolutions for temporal pattern extraction,
    followed by global pooling to produce fixed-size embedding.
    """
    def __init__(self, input_dim, hidden_dim=128, output_dim=256, dilations=[1, 2, 4, 8]):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Dilated convolutional blocks
        self.conv_blocks = nn.ModuleList()
        in_channels = input_dim
        
        for dilation in dilations:
            block = nn.Sequential(
                nn.Conv1d(in_channels, hidden_dim, kernel_size=3, 
                         padding=dilation, dilation=dilation),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            )
            self.conv_blocks.append(block)
            in_channels = hidden_dim
        
        # Global pooling
        self.pooling = AttentionPooling(hidden_dim)
        
        # Projection to output dimension
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            embedding: (batch, output_dim) - global sequence embedding
        """
        # Conv1d expects (batch, channels, length)
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        
        # Apply dilated convolutions
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Back to (batch, seq_len, hidden_dim)
        x = x.transpose(1, 2)
        
        # Global pooling
        pooled = self.pooling(x)  # (batch, hidden_dim)
        
        # Project to output dimension
        embedding = self.projection(pooled)  # (batch, output_dim)
        
        return embedding