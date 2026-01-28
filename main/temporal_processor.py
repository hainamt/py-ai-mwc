import torch
import torch.nn.functional as F
import torch.nn as nn


class TemporalProcessor(nn.Module):
    def __init__(self, hidden_channels, rnn_hidden, num_layers=1, dropout=0.3):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=hidden_channels,
            hidden_size=rnn_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.query = nn.Linear(rnn_hidden, rnn_hidden)
        self.key = nn.Linear(rnn_hidden, rnn_hidden)
        self.value = nn.Linear(rnn_hidden, rnn_hidden)
        self.out_channels = rnn_hidden

    def apply_attention(self, sequence, mask=None):
        q = self.query(sequence)
        k = self.key(sequence)
        v = self.value(sequence)
        attn_scores = torch.bmm(q, k.transpose(1, 2))
        attn_scores = attn_scores / (q.size(-1) ** 0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(1), float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        output = torch.bmm(attn_weights, v)
        return output

    def forward(self, graph_embeddings, sequence_lengths):
        device = graph_embeddings.device
        max_seq_len = max(sequence_lengths)
        batch_size = len(sequence_lengths)
        feature_dim = graph_embeddings.size(1)
        padded_embeddings = torch.zeros((batch_size, max_seq_len, feature_dim), device=device)
        start_idx = 0
        for i, seq_len in enumerate(sequence_lengths):
            padded_embeddings[i, :seq_len] = graph_embeddings[start_idx:start_idx + seq_len]
            start_idx += seq_len
        packed_embeddings = nn.utils.rnn.pack_padded_sequence(
            padded_embeddings, sequence_lengths, batch_first=True, enforce_sorted=False)
        rnn_output, _ = self.rnn(packed_embeddings)
        unpacked_output, _ = nn.utils.rnn.pad_packed_sequence(
            rnn_output, batch_first=True, padding_value=0.0)
        attention_mask = torch.zeros((batch_size, max_seq_len), device=device, dtype=torch.bool)
        for i, seq_len in enumerate(sequence_lengths):
            if seq_len < max_seq_len:
                attention_mask[i, seq_len:] = True
        attn_output = self.apply_attention(unpacked_output, attention_mask)
        sequence_repr = torch.zeros((batch_size, self.out_channels), device=device)
        for i, seq_len in enumerate(sequence_lengths):
            sequence_repr[i] = attn_output[i, seq_len - 1]

        return sequence_repr