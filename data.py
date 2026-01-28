import torch
from torch.utils.data import Dataset, DataLoader
import polars as pl
import numpy as np
from sklearn.model_selection import train_test_split



class APISequenceDataset(Dataset):
    """Dataset for API call sequences."""
    def __init__(self, sequences, labels):
        """
        Args:
            sequences: List of sequences (each is a list of API IDs)
            labels: List of labels
        """
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        # Convert to tensor
        if not isinstance(seq, torch.Tensor):
            seq = torch.tensor(seq, dtype=torch.long)
        
        return seq, label


def collate_fn(batch):
    """Custom collate function for variable-length sequences."""
    sequences, labels = zip(*batch)
    labels = torch.tensor(labels, dtype=torch.long)
    return list(sequences), labels


def load_data_from_parquet(parquet_path, api_col='api', label_col='label'):
    """
    Load data from parquet file.
    
    Args:
        parquet_path: Path to parquet file
        api_col: Column name for API sequences (already as list[int64])
        label_col: Column name for labels
    
    Returns:
        sequences: List of API sequences (list of lists)
        labels: List of labels
        vocab_size: Size of vocabulary (max API ID + 1)
    """
    print(f"Loading data from {parquet_path}...")
    df = pl.read_parquet(parquet_path)
    
    # API sequences are already list[int64]
    sequences = df[api_col].to_list()
    labels = df[label_col].to_list()
    
    # Calculate vocab size from max API ID
    max_api_id = max(max(seq) for seq in sequences if len(seq) > 0)
    vocab_size = max_api_id + 1  # +1 because IDs start from 0
    
    print(f"Loaded {len(sequences)} sequences")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Label distribution: {np.bincount(labels)}")
    
    return sequences, labels, vocab_size


def create_dataloaders(sequences, labels, test_size=0.2, batch_size=8, seed=42):
    """Create train and validation dataloaders."""
    # Split data
    train_seqs, val_seqs, train_labels, val_labels = train_test_split(
        sequences, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    
    # Create datasets
    train_dataset = APISequenceDataset(train_seqs, train_labels)
    val_dataset = APISequenceDataset(val_seqs, val_labels)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    return train_loader, val_loader