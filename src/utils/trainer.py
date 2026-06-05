"""
trainer.py
==========
Training loop for Hybrid QC-CNN.
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from .metrics import compute_metrics, AverageMeter


class HybridTrainer:

    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: dict,
                 device: Optional[torch.device] = None,
                 exp_dir: str = "./results"):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = self.model.to(device)

        print(f"[Trainer] Device: {device}")
        if hasattr(model, 'get_model_stats'):
            stats = model.get_model_stats()
            print(f"[Trainer] Model: {stats.get('model_type')}")
            print(f"[Trainer] Total params: {stats['total_params']:,}")
            if stats.get('use_quantum'):
                print(f"[Trainer] Quantum params: {stats.get('quantum_params', 0)}")
                print(f"[Trainer] Qubits: {stats.get('n_qubits')}, Layers: {stats.get('n_layers')}")

        train_cfg = config.get("training", {})
        self.epochs = int(train_cfg.get("epochs", 50))
        self.lr = float(train_cfg.get("learning_rate", 0.001))
        self.quantum_lr = float(train_cfg.get("quantum_lr", 0.01))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.0001))
        self.grad_clip = float(train_cfg.get("gradient_clip", 1.0))
        self.warmup_epochs = int(train_cfg.get("warmup_epochs", 5))

        es_cfg = train_cfg.get("early_stopping", {})
        self.early_stopping = es_cfg.get("enabled", True)
        self.patience = int(es_cfg.get("patience", 10))
        self.min_delta = float(es_cfg.get("min_delta", 0.0001))

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.criterion = self._build_criterion()

        self.use_amp = device.type == "cuda"
        if self.use_amp:
            from torch.cuda.amp import GradScaler
            self.scaler = GradScaler()
        else:
            self.scaler = None

        self.writer = SummaryWriter(log_dir=self.exp_dir / "logs" / "tensorboard")

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.no_improve_count = 0
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "lr": [], "quantum_lr": []
        }

    def _build_optimizer(self) -> optim.Optimizer:
        train_cfg = self.config.get("training", {})
        opt_name = train_cfg.get("optimizer", "adam")

        quantum_params = []
        classical_params = []

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if "quantum" in name or "qlayer" in name or "params" in name:
                    quantum_params.append(param)
                else:
                    classical_params.append(param)

        param_groups = [
            {"params": classical_params, "lr": self.lr, "weight_decay": self.weight_decay},
        ]
        if quantum_params:
            param_groups.append(
                {"params": quantum_params, "lr": self.quantum_lr, "weight_decay": 0.0}
            )

        if opt_name == "adam":
            return optim.Adam(param_groups)
        elif opt_name == "adamw":
            return optim.AdamW(param_groups)
        elif opt_name == "sgd":
            return optim.SGD(param_groups, momentum=0.9, nesterov=True)
        else:
            return optim.Adam(param_groups)

    def _build_scheduler(self):
        sched_name = self.config.get("training", {}).get("scheduler", "cosine")

        if sched_name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=1e-6
            )
        elif sched_name == "step":
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        elif sched_name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-7
            )
        return None

    def _build_criterion(self) -> nn.Module:
        loss_cfg = self.config.get("loss", {})
        loss_type = loss_cfg.get("type", "cross_entropy")
        smoothing = float(loss_cfg.get("label_smoothing", 0.1))

        if loss_type == "focal":
            return FocalLoss(gamma=float(loss_cfg.get("focal_gamma", 2.0)))
        else:
            return nn.CrossEntropyLoss(label_smoothing=smoothing)

    def _warmup_lr(self, epoch: int):
        """Linear warmup — always reads base LR from initial_lr snapshot."""
        if epoch < self.warmup_epochs:
            warmup_factor = (epoch + 1) / self.warmup_epochs
            for param_group in self.optimizer.param_groups:
                if "initial_lr" not in param_group:
                    param_group["initial_lr"] = float(param_group["lr"])
                param_group["lr"] = param_group["initial_lr"] * warmup_factor

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        pbar = tqdm(self.train_loader,
                    desc=f"Epoch {epoch+1}/{self.epochs} [Train]", leave=False)

        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            if self.use_amp:
                from torch.cuda.amp import autocast
                with autocast():
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            acc = (logits.argmax(1) == labels).float().mean().item()
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))
            pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}", "acc": f"{acc_meter.avg:.4f}"})

        return {"loss": loss_meter.avg, "accuracy": acc_meter.avg}

    @torch.no_grad()
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        loss_meter = AverageMeter()
        all_preds, all_labels = [], []

        pbar = tqdm(self.val_loader,
                    desc=f"Epoch {epoch+1}/{self.epochs} [Val]", leave=False)

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            preds = logits.argmax(1)
            loss_meter.update(loss.item(), images.size(0))
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        metrics = compute_metrics(
            np.array(all_preds), np.array(all_labels),
            num_classes=self.config.get("dataset", {}).get("num_classes", 43)
        )
        metrics["loss"] = loss_meter.avg
        return metrics

    def fit(self) -> Dict:
        print(f"\n{'='*60}")
        print(f"  Starting Training: {self.epochs} epochs")
        print(f"  Device: {self.device}")
        print(f"{'='*60}\n")

        for epoch in range(self.epochs):
            if epoch < self.warmup_epochs:
                self._warmup_lr(epoch)

            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate_epoch(epoch)

            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["accuracy"])
                elif epoch >= self.warmup_epochs:
                    self.scheduler.step()

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["lr"].append(float(self.optimizer.param_groups[0]["lr"]))

            self.writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
            self.writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
            self.writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
            self.writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
            self.writer.add_scalar("LR/classical", self.history["lr"][-1], epoch)

            print(f"Epoch [{epoch+1:3d}/{self.epochs}] | "
                  f"Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"Val Acc: {val_metrics['accuracy']:.4f} | "
                  f"LR: {self.history['lr'][-1]:.6f}")

            is_best = val_metrics["accuracy"] > self.best_val_acc + self.min_delta
            if is_best:
                self.best_val_acc = val_metrics["accuracy"]
                self.best_epoch = epoch + 1
                self.no_improve_count = 0
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                print(f"  ✓ New best: {self.best_val_acc:.4f}")
            else:
                self.no_improve_count += 1

            if (epoch + 1) % self.config.get("checkpoint", {}).get("save_every", 5) == 0:
                self.save_checkpoint(epoch, val_metrics, is_best=False)

            if self.early_stopping and self.no_improve_count >= self.patience:
                print(f"\n[Early Stopping] No improvement for {self.patience} epochs.")
                break

        print(f"\n{'='*60}")
        print(f"  Training Complete!")
        print(f"  Best Val Accuracy: {self.best_val_acc:.4f} at epoch {self.best_epoch}")
        print(f"{'='*60}\n")

        self._save_history()
        self.writer.close()
        return self.history

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        ckpt_dir = self.exp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        ckpt = {
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "best_val_acc": self.best_val_acc,
            "config": self.config,
            "history": self.history
        }

        if is_best:
            torch.save(ckpt, ckpt_dir / "best_model.pth")

        torch.save(ckpt, ckpt_dir / f"checkpoint_epoch_{epoch+1}.pth")

    def _save_history(self):
        history_path = self.exp_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"[Trainer] History saved to {history_path}")


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none',
                                               weight=self.alpha)
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()
