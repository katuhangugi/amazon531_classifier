
"""
Advanced Training Techniques
Includes ensemble methods, cross-validation, and model distillation
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Union
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import EnhancedTextClassifier
# from src.trainer import AmazonTrainer # Circular import risk? Trainer likely not needed here for these utility classes

class ModelEnsemble:
    """Ensemble of multiple models for improved predictions"""
    
    def __init__(
        self,
        models: List[EnhancedTextClassifier],
        weights: Optional[List[float]] = None
    ):
        self.models = models
        self.weights = weights if weights else [1.0/len(models)] * len(models)
        self.device = next(models[0].parameters()).device
        
        # Verify all models are on same device
        for model in self.models:
            model.to(self.device)
            model.eval()
            
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold: float = 0.5,
        top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Ensemble prediction by averaging probabilities
        """
        all_probs = []
        
        with torch.no_grad():
            for model in self.models:
                # Get raw logits/probs
                outputs = model(input_ids, attention_mask)
                logits = outputs['logits']
                probs = torch.sigmoid(logits)
                all_probs.append(probs)
        
        # Weighted average
        avg_probs = torch.zeros_like(all_probs[0])
        for prob, weight in zip(all_probs, self.weights):
            avg_probs += prob * weight
            
        if top_k is not None:
            # Select top-k
            topk_vals, topk_indices = torch.topk(avg_probs, top_k, dim=1)
            preds = torch.zeros_like(avg_probs)
            preds.scatter_(1, topk_indices, (topk_vals > threshold).float())
        else:
            preds = (avg_probs > threshold).float()
            
        return preds, avg_probs

class KFoldCrossValidator:
    """K-Fold Cross Validation for robust evaluation"""
    
    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        
    def split(self, n_samples: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create K-fold splits
        Returns list of (train_indices, val_indices)
        """
        indices = np.arange(n_samples)
        np.random.seed(self.random_state)
        np.random.shuffle(indices)
        
        fold_size = n_samples // self.n_splits
        splits = []
        
        for i in range(self.n_splits):
            start = i * fold_size
            end = (i + 1) * fold_size if i < self.n_splits - 1 else n_samples
            
            val_idx = indices[start:end]
            train_idx = np.concatenate([indices[:start], indices[end:]])
            
            splits.append((train_idx, val_idx))
            
        return splits

class LabelSmoothingLoss(nn.Module):
    """Label smoothing for multi-label classification"""
    
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # labels is binary [batch, num_labels]
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')(logits, labels)
        
        # Smooth labels: 1 -> 1-epsilon, 0 -> epsilon
        # For multi-label, we smooth each binary target
        # Logic: BCE = - [y * log(p) + (1-y) * log(1-p)]
        # Smoothed target y_s = y(1-s) + (1-y)s = y - ys + s - ys = y(1-2s) + s?
        # Usually for multi-class it's different.
        # For simple BCE smoothing:
        with torch.no_grad():
            targets = labels * (1 - self.smoothing) + 0.5 * self.smoothing
            
        loss = nn.BCEWithLogitsLoss()(logits, targets)
        return loss

class ExponentialMovingAverage:
    """Exponential Moving Average for model parameters"""
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
                
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
                
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
                
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
                
