import torch
from torch_geometric.data import Batch


class TemporalGraphDataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, **kwargs):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.kwargs = kwargs
        self.indices = list(range(len(dataset)))

    def __iter__(self):
        if self.shuffle:
            import random
            random.shuffle(self.indices)

        batches = [self.indices[i:i + self.batch_size]
                for i in range(0, len(self.indices), self.batch_size)]

        for batch_indices in batches:
            # Get batch data
            batch_snapshots = []
            batch_global_graphs = []
            batch_lengths = []
            batch_labels = []

            for idx in batch_indices:
                snapshots, global_graph = self.dataset[idx]
                batch_snapshots.extend(snapshots)
                batch_global_graphs.append(global_graph)
                batch_lengths.append(len(snapshots))

                if hasattr(snapshots[0], 'y'):
                    batch_labels.append(snapshots[0].y.item())

            batched_snapshots = Batch.from_data_list(batch_snapshots)
            batched_global_graphs = Batch.from_data_list(batch_global_graphs)

            if batch_labels:
                batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            else:
                batch_labels = None

            yield batched_snapshots, batched_global_graphs, batch_lengths, batch_labels

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size