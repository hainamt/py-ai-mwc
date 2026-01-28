import torch
from torch_geometric.data import Data, Dataset
from polars import DataFrame
from typing import List


class APICallTemporalGraphDataset(Dataset):
    def __init__(self, df: DataFrame, sgt_df: DataFrame, node_ids: list, transform=None):
        super().__init__(transform)
        self.df = df
        self.sgt_df = sgt_df['sgt']
        self.sequence_column = df["sequence"]
        self.feature_column = df["gauss_split_sequence"]
        self.label_column = df["label"]
        self.transform = transform
        self.num_nodes = len(node_ids)
        self.node_ids = node_ids
        self.global_onehot = torch.eye(self.num_nodes)

    def __len__(self):
        return self.df.shape[0]

    def _build_sgt_data(self, global_sequence: list, global_sgt: list):
        nodes_in_graph = set(global_sequence)
        nodes_in_graph = sorted(nodes_in_graph)
        node_id2local = {nid: i for i, nid in enumerate(nodes_in_graph)}

        sgt_graph = {(item['dst'], item['src']): item['weight'] for item in global_sgt}
        edge_list = [(node_id2local[src], node_id2local[dst]) for (src, dst) in sgt_graph.keys()]
        edge_weight = list(sgt_graph.values())

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weight, dtype=torch.float)
        node_indices = torch.tensor(nodes_in_graph, dtype=torch.long)
        x = self.global_onehot[node_indices]

        global_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_weight
        )

        if self.transform:
            global_data = self.transform(global_data)

        return global_data

    def __getitem__(self, idx):
        global_sequence = self.df['sequence'][idx].to_list()
        global_sgt = self.sgt_df[idx].to_list()
        sequence_list = self.feature_column[idx]
        label = self.label_column[idx]

        global_graph = self._build_sgt_data(global_sequence, global_sgt)

        snapshots: List[Data] = []
        for sequence in sequence_list:
            unique_nodes = set(sequence)
            unique_nodes = sorted(unique_nodes)

            sequence = torch.tensor(sequence, dtype=torch.long)
            x = self.global_onehot[unique_nodes]

            id2local = {item: i for i, item in enumerate(unique_nodes)}
            edge_index_local = torch.tensor(
                [[id2local[s.item()] for s in sequence[:-1]],
                 [id2local[d.item()] for d in sequence[1:]]],
                dtype=torch.long
            )

            data = Data(
                edge_index=edge_index_local,
                x=x,
                y=torch.tensor(label)
            )
            snapshots.append(data)

        return snapshots, global_graph
