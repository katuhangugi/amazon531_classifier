"""
Unsupervised and Self-Supervised Pre-training
Includes: MLM, Contrastive Learning, and Domain-Adaptive Pre-training
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    AutoModelForMaskedLM,
    get_cosine_schedule_with_warmup
)
# Use torch.amp for mixed precision
from torch.amp import autocast, GradScaler
from tqdm import tqdm

class MLMDataset(Dataset):
    """Dataset for Masked Language Modeling"""
    
    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 531,
        mlm_probability: float = 0.15
    ):
        # Filter empty/short texts to prevent "no masked tokens" NaN loss
        original_len = len(texts)
        self.texts = [t for t in texts if t and len(t.strip()) > 10]
        dropped = original_len - len(self.texts)
        if dropped > 0:
            print(f"Dropped {dropped} documents (too short/empty) from MLM dataset.")
            
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        
        # Special token IDs
        self.mask_token_id = tokenizer.mask_token_id
        self.pad_token_id = tokenizer.pad_token_id
        self.vocab_size = len(tokenizer)
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)
        
        # Create labels (-100 for unmasked tokens)
        labels = input_ids.clone()
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        
        special_tokens_mask = self.tokenizer.get_special_tokens_mask(labels.tolist(), already_has_special_tokens=True)
        probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)
        probability_matrix.masked_fill_(input_ids == self.pad_token_id, value=0.0)
        
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        labels[~masked_indices] = -100  # We only compute loss on masked tokens
        
        # 80% of the time, we replace masked input tokens with mask_token
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.mask_token_id
        
        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]
        
        # The rest of the time we keep the masked input tokens unchanged
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

class ContrastiveLearningModel(nn.Module):
    """Contrastive learning model for text representation"""
    
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        projection_dim: int = 531,
        temperature: float = 0.07
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        self.projection = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
            nn.ReLU(),
            nn.Linear(self.config.hidden_size, projection_dim)
        )
        self.temperature = temperature
        
    def encode(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = (outputs.last_hidden_state * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_embeddings / sum_mask
        
    def forward(self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2):
        emb_1 = self.encode(input_ids_1, attention_mask_1)
        emb_2 = self.encode(input_ids_2, attention_mask_2)
        
        z_1 = nn.functional.normalize(self.projection(emb_1), dim=1)
        z_2 = nn.functional.normalize(self.projection(emb_2), dim=1)
        
        # Cosine similarity
        features = torch.cat([z_1.unsqueeze(1), z_2.unsqueeze(1)], dim=1)
        batch_size = features.shape[0]
        
        labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.to(z_1.device)
        
        features = torch.cat([z_1, z_2], dim=0)
        similarity_matrix = torch.matmul(features, features.T)
        
        # Filter out self-similarity from the mask
        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(z_1.device)
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
        
        # Positives
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
        
        # Negatives
        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
        
        logits = torch.cat([positives, negatives], dim=1)
        logits = logits / self.temperature
        
        labels_idx = torch.zeros(batch_size * 2).long().to(z_1.device) # Target is 0 (the first one is positive)
        
        loss = nn.CrossEntropyLoss()(logits, labels_idx)
        return loss

class UnsupervisedPretrainer:
    """Unsupervised pre-training for domain adaptation"""
    
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        device: str = "auto",
        output_dir: str = "./pretrained"
    ):
        self.model_name = model_name
        # Ensure self.device is always a torch.device object
        if device == "auto":
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Determine AMP dtype
        # Now self.device is guaranteed to be a torch.device object
        if self.device.type == 'cuda':
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                print("using bfloat16 for mixed precision in pretrainer")
            elif torch.cuda.is_available(): # This condition is technically redundant if self.device.type == 'cuda'
                self.amp_dtype = torch.float16
                print("using float16 for mixed precision in pretrainer")
            else:
                # Fallback if CUDA is selected but not available (e.g., on a machine without GPU)
                self.amp_dtype = None 
        else:
            self.amp_dtype = None # AMP disabled for CPU
        
    def pretrain_mlm(
        self,
        texts: List[str],
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 5e-5,
        max_length: int = 531,
        mlm_probability: float = 0.15,
        use_amp: bool = True,
        max_grad_norm: float = 1.0,
        warmup_ratio: float = 0.1
    ):
        print("Initializing MLM Pre-training...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        # Ensure model is in float32 for AMP stability (GradScaler expects FP32 master weights)
        model = model.float()
        model.to(self.device)
        # Ensure model is in float32 for AMP stability
        model = model.float()
        
        dataset = MLMDataset(texts, tokenizer, max_length, mlm_probability)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        
        # Scheduler
        num_training_steps = len(loader) * num_epochs
        num_warmup_steps = int(num_training_steps * warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )
        
        # GradScaler is only needed for fp16, not bf16
        use_scaler = use_amp and (self.amp_dtype == torch.float16)
        scaler = GradScaler(enabled=use_scaler) if use_scaler else None
        
        model.train()
        for epoch in range(num_epochs):
            total_loss = 0
            pbar = tqdm(loader, desc=f"MLM Epoch {epoch+1}/{num_epochs}")
            for batch in pbar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                # Only enable autocast if AMP is requested AND a valid AMP dtype is determined
                autocast_enabled = use_amp and self.amp_dtype is not None
                with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=autocast_enabled):
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                
                if torch.isnan(loss):
                    print("Warning: NaN loss detected! Skipping batch.")
                    optimizer.zero_grad()
                    continue
                    
                if autocast_enabled and scaler: # Check autocast_enabled for scaler too
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer) # Unscale gradients before clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                
                scheduler.step()
                    
                total_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
        # Save
        save_path = os.path.join(self.output_dir, "mlm_pretrained")
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"MLM model saved to {save_path}")
        return save_path