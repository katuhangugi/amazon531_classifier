
"""
Self-Supervised Learning for Amazon-531
Includes: SimCSE, Barlow Twins, VICReg
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoConfig
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

class SimCSEModel(nn.Module):
    def __init__(self, model_name="microsoft/deberta-v3-base", temperature=0.05, pooler_type="cls"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.temperature = temperature
        self.pooler_type = pooler_type
        
    def pool(self, hidden_states, attention_mask):
        if self.pooler_type == "cls":
            return hidden_states[:, 0]
        elif self.pooler_type == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            return torch.sum(hidden_states * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
        return hidden_states[:, 0]
            
    def forward(self, input_ids, attention_mask, return_embedding=False):
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        embedding = self.pool(outputs.last_hidden_state, attention_mask)
        if return_embedding: return embedding
        return embedding
    
    def simcse_loss(self, embs1, embs2):
        z1 = F.normalize(embs1, dim=1)
        z2 = F.normalize(embs2, dim=1)
        sim = torch.matmul(z1, z2.T) / self.temperature
        labels = torch.arange(z1.size(0)).to(z1.device)
        return F.cross_entropy(sim, labels)

class BarlowTwinsModel(nn.Module):
    def __init__(self, model_name="microsoft/deberta-v3-base", projection_dim=8192, lambd=5e-3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.lambd = lambd
        hidden_dim = self.encoder.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
            nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
            nn.Linear(2048, projection_dim)
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        emb = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.projector(emb)
    
    def barlow_twins_loss(self, z1, z2):
        c = torch.matmul(z1.T, z2) / z1.size(0)
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = (c.flatten()[:-1].view(c.shape[0]-1, c.shape[0]+1)[:, 1:].flatten()).pow_(2).sum()
        return on_diag + self.lambd * off_diag

class SelfSupervisedTrainer:
    def __init__(self, model, device, method="simcse", lr=3e-5, use_amp=True):
        self.model = model
        self.device = device
        self.method = method
        self.use_amp = use_amp
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.scaler = GradScaler() if use_amp else None
        
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        for batch in tqdm(dataloader):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    if self.method == "simcse":
                        z1 = self.model(input_ids, attention_mask)
                        z2 = self.model(input_ids, attention_mask)
                        loss = self.model.simcse_loss(z1, z2)
                    elif self.method == "barlow_twins":
                        z1 = self.model(input_ids, attention_mask)
                        z2 = self.model(input_ids, attention_mask)
                        loss = self.model.barlow_twins_loss(z1, z2)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            total_loss += loss.item()
        return total_loss / len(dataloader)
