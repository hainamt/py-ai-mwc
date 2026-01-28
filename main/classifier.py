import torch
import torch.nn as nn
from encoder import SnapshotEncoder, GlobalGraphEncoder
from temporal_processor import TemporalProcessor


class TemporalGCNClassifier(nn.Module):
    def __init__(self,
                 in_channels,
                 snapshot_hidden_channels,
                 global_hidden_channels,
                 rnn_hidden,
                 linear_dim,
                 num_classes,
                 num_layers=1,
                 dropout=0.3):
        super().__init__()

        self.snapshot_encoder = SnapshotEncoder(in_channels, snapshot_hidden_channels, dropout)
        self.global_encoder = GlobalGraphEncoder(in_channels, global_hidden_channels, dropout)
        self.temporal_processor = TemporalProcessor(snapshot_hidden_channels, rnn_hidden, num_layers, dropout)

        self.classifier_with_global = nn.Sequential(
            nn.Linear(rnn_hidden + global_hidden_channels, linear_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(linear_dim, num_classes)
        )

        self.classifier_temporal_only = nn.Sequential(
            nn.Linear(rnn_hidden, rnn_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden, num_classes)
        )

    def get_snapshot_embeddings(self, node_embeddings, batch_indices):
        num_graphs = batch_indices.max().item() + 1
        graph_embeddings = []

        for i in range(num_graphs):
            mask = (batch_indices == i)
            graph_emb = node_embeddings[mask].mean(dim=0)
            graph_embeddings.append(graph_emb)

        return torch.stack(graph_embeddings)

    def forward(self, snapshots_data, sequence_lengths, global_graph_data=None):
        device = snapshots_data.x.device
        batch_size = len(sequence_lengths)

        embeddings = self.snapshot_encoder(snapshots_data.x, snapshots_data.edge_index)
        snapshot_embeddings = self.get_snapshot_embeddings(embeddings, snapshots_data.batch)

        sequence_repr = self.temporal_processor(snapshot_embeddings, sequence_lengths)

        if global_graph_data is not None:
            global_node_embeddings = self.global_encoder(
                global_graph_data.x,
                global_graph_data.edge_index,
                getattr(global_graph_data, 'edge_attr', None)
            )

            global_batch_indices = global_graph_data.batch
            global_graph_embeddings = []

            for i in range(batch_size):
                mask = (global_batch_indices == i)
                if mask.sum() > 0:
                    global_emb = global_node_embeddings[mask].mean(dim=0)
                    global_graph_embeddings.append(global_emb)
                else:
                    global_graph_embeddings.append(torch.zeros(self.global_encoder.out_channels, device=device))

            global_graph_embeddings = torch.stack(global_graph_embeddings)

            # Combine representations and classify
            combined_repr = torch.cat([sequence_repr, global_graph_embeddings], dim=1)
            logits = self.classifier_with_global(combined_repr)
        else:
            # Use temporal data only
            logits = self.classifier_temporal_only(sequence_repr)

        return logits