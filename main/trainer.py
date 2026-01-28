import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import json
from datetime import datetime


class TemporalGraphTrainer:
    def __init__(
            self,
            model,
            optimizer=None,
            criterion=None,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            scheduler=None
    ):
        self.model = model
        self.optimizer = optimizer if optimizer else optim.Adam(model.parameters(), lr=0.001)
        self.criterion = criterion if criterion else nn.CrossEntropyLoss()
        self.device = device
        self.scheduler = scheduler
        self.model.to(self.device)

        self.timestamp = datetime.now().strftime("%d%m%y%H%M")
        self.checkpoint_base = f"best_model_{self.timestamp}"
        self.metrics_log = []

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        predictions = []
        targets = []

        for batch_data in tqdm(train_loader, desc="Training"):
            batch_snapshots, batch_global_graphs, batch_lengths, batch_labels = batch_data

            batch_snapshots = batch_snapshots.to(self.device)
            batch_global_graphs = batch_global_graphs.to(self.device)
            batch_labels = batch_labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(batch_snapshots, batch_lengths, batch_global_graphs)
            loss = self.criterion(outputs, batch_labels)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            predictions.extend(preds.cpu().numpy())
            targets.extend(batch_labels.cpu().numpy())

        accuracy = accuracy_score(targets, predictions)
        f1 = f1_score(targets, predictions, average='weighted')

        return total_loss / len(train_loader), accuracy, f1

    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0
        predictions = []
        targets = []

        with torch.no_grad():
            for batch_data in tqdm(val_loader, desc="Evaluating"):
                batch_snapshots, batch_global_graphs, batch_lengths, batch_labels = batch_data

                batch_snapshots = batch_snapshots.to(self.device)
                batch_global_graphs = batch_global_graphs.to(self.device)
                batch_labels = batch_labels.to(self.device)

                outputs = self.model(batch_snapshots, batch_lengths, batch_global_graphs)
                loss = self.criterion(outputs, batch_labels)
                total_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                predictions.extend(preds.cpu().numpy())
                targets.extend(batch_labels.cpu().numpy())

        accuracy = accuracy_score(targets, predictions)
        f1 = f1_score(targets, predictions, average='weighted')

        return total_loss / len(val_loader), accuracy, f1

    def save_checkpoint(self, epoch, train_metrics, val_metrics, is_best=False):
        train_loss, train_acc, train_f1 = train_metrics
        val_loss, val_acc, val_f1 = val_metrics

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'train_f1': train_f1
        }

        checkpoint_path = f"{self.checkpoint_base}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f"Model checkpoint saved at {checkpoint_path}")

        if is_best:
            best_checkpoint_path = f"{self.checkpoint_base}_best.pt"
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Best model so far saved at {best_checkpoint_path}")

        epoch_metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
        }
        self.metrics_log.append(epoch_metrics)

        with open(f"{self.checkpoint_base}_metrics.json", 'w') as f:
            json.dump(self.metrics_log, f, indent=4)

    def train(self, train_loader, val_loader, num_epochs, patience=10):
        best_val_loss = float('inf')
        patience_counter = 0
        train_metrics = []
        val_metrics = []

        for epoch in range(num_epochs):
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader)
            train_metrics.append((train_loss, train_acc, train_f1))

            val_loss, val_acc, val_f1 = self.evaluate(val_loader)
            val_metrics.append((val_loss, val_acc, val_f1))

            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}, F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")

            if self.scheduler:
                self.scheduler.step(val_loss)
            is_best = val_loss < best_val_loss

            self.save_checkpoint(
                epoch + 1,
                (train_loss, train_acc, train_f1),
                (val_loss, val_acc, val_f1),
                is_best
            )

            if is_best:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs")
                break

        return train_metrics, val_metrics

    def predict(self, test_loader):
        self.model.eval()
        predictions = []

        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Predicting"):
                batch_snapshots, batch_global_graphs, batch_lengths, _ = batch_data

                batch_snapshots = batch_snapshots.to(self.device)
                batch_global_graphs = batch_global_graphs.to(self.device)

                outputs = self.model(batch_snapshots, batch_lengths, batch_global_graphs)

                _, preds = torch.max(outputs, 1)
                predictions.extend(preds.cpu().numpy())

        return np.array(predictions)