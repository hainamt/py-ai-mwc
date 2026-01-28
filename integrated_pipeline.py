import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch_geometric.data import Data
from boundary_cnn import BoundaryCNN, SlidingWindowSegmenter
from graph_forward import GCNEncoder, TemporalRNN
from temp_cnn_pool import CNNTemporal



class SequenceToSubgraphPipeline:
    """
    Complete pipeline for converting API sequences to subgraphs using
    sliding windows and learned boundary scores with one-hot encoding.
    """
    def __init__(self, vocab_size, window_length=64, stride=32, keep_ratio=0.4, 
                 hidden_dim=128, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.vocab_size = vocab_size
        
        # Boundary model (input_dim = vocab_size for one-hot)
        self.boundary_model = BoundaryCNN(
            input_dim=vocab_size,
            hidden_dim=hidden_dim,
            kernel_sizes=[3, 5, 7]
        ).to(device)
        
        # Segmenter
        self.segmenter = SlidingWindowSegmenter(
            window_length=window_length,
            stride=stride,
            keep_ratio=keep_ratio
        )
        
    def onehot_encode(self, sequence, vocab_size):
        """
        Convert sequence of API IDs to one-hot encoding.
        
        Args:
            sequence: (T,) array of API IDs
            vocab_size: Number of unique APIs
        Returns:
            (T, vocab_size) one-hot encoded tensor
        """
        device = next(self.boundary_model.parameters()).device
        seq_len = len(sequence)
        onehot = torch.zeros(seq_len, vocab_size, device=device)
        onehot[torch.arange(seq_len), sequence] = 1
        return onehot
    
    def process_sequence(self, api_sequence):
        """
        Process a single API sequence through the complete pipeline.
        
        Args:
            api_sequence: List or array of API IDs
        Returns:
            Dictionary with:
                - windows: List of (start, end) tuples for selected windows
                - subgraphs: List of subgraph dictionaries
                - boundary_scores: Array of boundary scores
                - window_scores: Array of window scores
        """
        # Convert to tensor
        if isinstance(api_sequence, list):
            api_sequence = np.array(api_sequence)
        
        device = next(self.boundary_model.parameters()).device
        api_tensor = torch.tensor(api_sequence, dtype=torch.long, device=device)
        
        # One-hot encode
        X = self.onehot_encode(api_tensor, self.vocab_size)
        X = X.unsqueeze(0)  # Add batch dimension (1, T, vocab_size)
        
        # Get boundary scores
        with torch.no_grad():
            boundary_scores = self.boundary_model(X).squeeze(0)  # (T,)
        
        # Create windows
        windows = self.segmenter.create_windows(len(api_sequence))
        
        # Aggregate window scores
        window_scores = self.segmenter.aggregate_scores(boundary_scores, windows)
        
        # Select top windows
        selected_windows = self.segmenter.select_windows(windows, window_scores)
        
        # Build subgraphs for selected windows
        subgraphs = []
        for start, end in selected_windows:
            subgraph = build_subgraph(api_sequence[start:end])
            subgraph['window'] = (start, end)
            subgraphs.append(subgraph)
        
        return {
            'windows': selected_windows,
            'subgraphs': subgraphs,
            'boundary_scores': boundary_scores.cpu().numpy(),
            'window_scores': window_scores,
            'num_windows_total': len(windows),
            'num_windows_selected': len(selected_windows)
        }
    
    def train_self_supervised(self, sequences, epochs=10, lr=0.001, batch_size=32):
        """
        Train the boundary model in a self-supervised manner using prediction error.
        
        Args:
            sequences: List of API sequences
            epochs: Number of training epochs
            lr: Learning rate
            batch_size: Batch size
        """
        optimizer = torch.optim.Adam(self.boundary_model.parameters(), lr=lr)
        
        # Simple predictor for future tokens (for self-supervised signal)
        device = next(self.boundary_model.parameters()).device
        predictor = nn.Sequential(
            nn.Linear(self.vocab_size, self.vocab_size),
            nn.ReLU(),
            nn.Linear(self.vocab_size, self.vocab_size)
        ).to(device)
        pred_optimizer = torch.optim.Adam(predictor.parameters(), lr=lr)
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            # Process sequences in batches (simplified - assumes equal length for batching)
            for seq in sequences[:batch_size]:  # For demo, just use first batch_size sequences
                if len(seq) < 10:  # Skip very short sequences
                    continue
                    
                # Convert to tensor and one-hot
                device = next(self.boundary_model.parameters()).device
                seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)
                X = self.onehot_encode(seq_tensor, self.vocab_size).unsqueeze(0)
                
                # Get boundary scores
                boundary_scores = self.boundary_model(X).squeeze(0)  # (T,)
                
                # Compute prediction error as proxy for novelty/boundary
                # Predict next token from current token
                pred_logits = predictor(X.squeeze(0)[:-1])  # (T-1, vocab_size)
                targets = seq_tensor[1:]  # (T-1,)
                
                # Prediction loss
                pred_loss = F.cross_entropy(pred_logits, targets, reduction='none')  # (T-1,)
                
                # Encourage boundary scores to correlate with prediction error
                # High prediction error -> likely a boundary point
                pred_error_normalized = (pred_loss - pred_loss.mean()) / (pred_loss.std() + 1e-8)
                boundary_target = torch.sigmoid(pred_error_normalized)
                
                # Pad to match length
                boundary_target = F.pad(boundary_target, (0, 1), value=0)
                
                # Boundary loss: MSE between predicted scores and target
                boundary_loss = F.mse_loss(boundary_scores, boundary_target)
                
                # Regularization: encourage sparse boundaries
                sparsity_loss = -torch.mean(boundary_scores * torch.log(boundary_scores + 1e-8) + 
                                           (1 - boundary_scores) * torch.log(1 - boundary_scores + 1e-8))
                
                # Combined loss
                loss = boundary_loss + 0.01 * sparsity_loss + pred_loss.mean()
                
                # Update
                optimizer.zero_grad()
                pred_optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                pred_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            if num_batches > 0:
                avg_loss = total_loss / num_batches
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("Training completed!")

    
class SequenceToGlobalEmbeddingPipeline:
    """
    Pipeline for converting API sequences to global embeddings using
    CNN temporal + global pooling with one-hot encoding.
    """
    def __init__(self, vocab_size, hidden_dim=128, output_dim=256,
                 dilations=[1, 2, 4, 8], device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.vocab_size = vocab_size
        self.output_dim = output_dim
        
        # Temporal CNN model
        self.model = CNNTemporal(
            input_dim=vocab_size,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dilations=dilations
        ).to(device)
    
    def onehot_encode(self, sequence, vocab_size):
        """Convert sequence to one-hot encoding."""
        device = next(self.model.parameters()).device
        seq_len = len(sequence)
        onehot = torch.zeros(seq_len, vocab_size, device=device)
        onehot[torch.arange(seq_len), sequence] = 1
        return onehot
    
    def encode_sequence(self, api_sequence):
        """
        Encode a single API sequence to global embedding.
        
        Args:
            api_sequence: List or array of API IDs
        Returns:
            embedding: (output_dim,) numpy array - global embedding
        """
        if isinstance(api_sequence, list):
            api_sequence = np.array(api_sequence)
        
        device = next(self.model.parameters()).device
        api_tensor = torch.tensor(api_sequence, dtype=torch.long, device=device)
        X = self.onehot_encode(api_tensor, self.vocab_size)
        X = X.unsqueeze(0)  # (1, T, vocab_size)
        
        with torch.no_grad():
            embedding = self.model(X).squeeze(0)  # (output_dim,)
        
        return embedding.cpu().numpy()
    
    def train_supervised(self, sequences, labels, epochs=10, lr=0.001, batch_size=32):
        """
        Train model for classification task.
        
        Args:
            sequences: List of API sequences
            labels: List of labels
            epochs: Number of training epochs
            lr: Learning rate
            batch_size: Batch size
        """
        # Add classifier head
        device = next(self.model.parameters()).device
        num_classes = len(set(labels))
        classifier = nn.Linear(self.output_dim, num_classes).to(device)
        
        optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(classifier.parameters()), 
            lr=lr
        )
        
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            # Simple batching
            indices = np.random.permutation(len(sequences))[:batch_size]
            
            for idx in indices:
                seq = sequences[idx]
                label = labels[idx]
                
                if len(seq) < 5:
                    continue
                
                # Convert to tensor
                device = next(self.model.parameters()).device
                seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)
                X = self.onehot_encode(seq_tensor, self.vocab_size).unsqueeze(0)
                
                # Forward pass
                embedding = self.model(X)
                logits = classifier(embedding)
                
                # Loss
                target = torch.tensor([label], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits, target)
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += 1
            
            if total > 0:
                avg_loss = total_loss / total
                accuracy = correct / total
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Acc: {accuracy:.3f}")
        
        print("Training completed!")
        return classifier


class IntegratedPipeline(nn.Module):
    """
    Full integrated pipeline:
    Sequence → [Path1: Subgraphs → GCN → RNN] + [Path2: Temporal CNN Pooling] → Classifier
    """
    def __init__(self, vocab_size, num_classes, 
                 embedding_dim=64, gcn_hidden=128, gcn_output=128,
                 rnn_hidden=128, cnn_hidden=128, cnn_output=256,
                 window_length=64, stride=32, keep_ratio=0.4,
                 rnn_type='lstm', device='cuda'):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        # Embedding layer (shared)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # === Path 1: Subgraph → GCN → RNN ===
        # Boundary detection for segmentation
        self.boundary_model = BoundaryCNN(
            input_dim=embedding_dim,
            hidden_dim=128,
            kernel_sizes=[3, 5, 7]
        )
        
        # Segmenter
        self.segmenter = SlidingWindowSegmenter(
            window_length=window_length,
            stride=stride,
            keep_ratio=keep_ratio
        )
        
        # GCN for encoding subgraphs
        self.gcn = GCNEncoder(
            input_dim=embedding_dim,
            hidden_dim=gcn_hidden,
            output_dim=gcn_output,
            num_layers=2
        )
        
        self.rnn = TemporalRNN(
            input_dim=gcn_output,
            hidden_dim=rnn_hidden,
            num_layers=2,
            rnn_type=rnn_type
        )
        
        self.temporal_cnn = CNNTemporal(
            input_dim=embedding_dim,
            hidden_dim=cnn_hidden,
            output_dim=cnn_output,
            dilations=[1, 2, 4, 8]
        )
        
        # === Classifier ===
        combined_dim = rnn_hidden + cnn_output
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(combined_dim // 2, num_classes)
        )
    
    @property
    def device(self):
        """Get current device of the model."""
        return next(self.parameters()).device
        
    def build_subgraph_data_from_embeddings(self, api_sequence, window_embeddings):
        """
        Build subgraph from a window with pre-computed embeddings.
        
        Args:
            api_sequence: List of API IDs in the window
            window_embeddings: (window_len, embedding_dim) tensor - embeddings for this window
        Returns:
            Data object for PyG
        """
        device = window_embeddings.device  # Use device from input tensor
        
        if len(api_sequence) < 2:
            # Single node graph
            x = window_embeddings  # (window_len, embedding_dim) or (1, embedding_dim)
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            return Data(x=x, edge_index=edge_index)
        
        # Group by unique nodes
        node_ids = sorted(set(api_sequence))
        node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        
        # Aggregate embeddings for each unique node (mean pooling)
        x_list = []
        for nid in node_ids:
            # Find all positions where this API appears
            positions = [i for i, api_id in enumerate(api_sequence) if api_id == nid]
            node_embeddings = window_embeddings[positions]  # (num_occurrences, embedding_dim)
            aggregated = node_embeddings.mean(dim=0)  # (embedding_dim,)
            x_list.append(aggregated)
        
        x = torch.stack(x_list)  # (num_unique_nodes, embedding_dim)
        
        # Build edges from sequence
        edges = []
        for i in range(len(api_sequence) - 1):
            src = node_id_to_idx[api_sequence[i]]
            dst = node_id_to_idx[api_sequence[i + 1]]
            edges.append([src, dst])
        
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long, device=device).t()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        
        return Data(x=x, edge_index=edge_index)
    
    def path1_subgraph_gcn_rnn(self, x, api_sequence):
        """
        Path 1: Segment → Subgraphs → GCN → RNN
        
        Args:
            x: (seq_len, embedding_dim) - embedded sequence
            api_sequence: List of API IDs
        Returns:
            (rnn_hidden,) - RNN output
        """
        # Get boundary scores
        boundary_scores = self.boundary_model(x.unsqueeze(0)).squeeze(0)  # (seq_len,)
        
        # Create windows
        windows = self.segmenter.create_windows(len(api_sequence))
        
        # Aggregate scores and select windows
        window_scores = self.segmenter.aggregate_scores(boundary_scores, windows)
        selected_windows = self.segmenter.select_windows(windows, window_scores)
        
        # Build subgraphs for selected windows
        subgraph_embeddings = []
        for start, end in selected_windows:
            window_seq = api_sequence[start:end]
            # Pass embeddings as tensor slice instead of full embeddings
            window_embeddings = x[start:end]  # (window_len, embedding_dim) on same device
            subgraph_data = self.build_subgraph_data_from_embeddings(window_seq, window_embeddings)
            
            # Process through GCN
            batch = torch.zeros(subgraph_data.x.size(0), dtype=torch.long, device=x.device)
            graph_emb = self.gcn(subgraph_data.x, subgraph_data.edge_index, batch)
            subgraph_embeddings.append(graph_emb.squeeze(0))
        
        if not subgraph_embeddings:
            # Fallback: use zero embedding
            return torch.zeros(self.rnn.hidden_dim, device=x.device)
        
        # Stack into sequence: (num_windows, gcn_output)
        graph_sequence = torch.stack(subgraph_embeddings)
        
        # Process through RNN: (1, num_windows, gcn_output) → (rnn_hidden,)
        rnn_output = self.rnn(graph_sequence.unsqueeze(0))
        
        return rnn_output.squeeze(0)
    
    def path2_temporal_cnn(self, x):
        """
        Path 2: Temporal CNN with Global Pooling
        
        Args:
            x: (seq_len, embedding_dim)
        Returns:
            (cnn_output,) - Global embedding
        """
        # CNNTemporal expects (batch, seq_len, input_dim)
        global_emb = self.temporal_cnn(x.unsqueeze(0))
        return global_emb.squeeze(0)
    
    def forward(self, api_sequence):
        """
        Forward pass through the full pipeline.
        
        Args:
            api_sequence: (seq_len,) tensor of API IDs or list
        Returns:
            (num_classes,) - logits
        """
        # Convert to tensor if needed
        if isinstance(api_sequence, list):
            api_sequence = torch.tensor(api_sequence, dtype=torch.long, device=self.device)
        else:
            api_sequence = api_sequence.to(self.device)
        
        # Embed sequence
        x = self.embedding(api_sequence)  # (seq_len, embedding_dim)
        
        # Path 1: Subgraphs → GCN → RNN
        rnn_features = self.path1_subgraph_gcn_rnn(x, api_sequence.cpu().tolist())
        
        # Path 2: Temporal CNN → Global Pooling
        cnn_features = self.path2_temporal_cnn(x)
        
        # Combine features
        combined = torch.cat([rnn_features, cnn_features], dim=0)
        
        # Classify
        logits = self.classifier(combined)
        
        return logits
    
    def forward_batch(self, batch_sequences, batch_labels=None):
        """
        Process a batch of sequences.
        
        Args:
            batch_sequences: List of sequences (each is a tensor or list)
            batch_labels: Optional tensor of labels (batch_size,)
        Returns:
            logits: (batch_size, num_classes)
            loss: If labels provided
        """
        logits_list = []
        
        for seq in batch_sequences:
            logits = self.forward(seq)
            logits_list.append(logits)
        
        logits = torch.stack(logits_list)
        
        if batch_labels is not None:
            loss = F.cross_entropy(logits, batch_labels.to(self.device))
            return logits, loss
        
        return logits