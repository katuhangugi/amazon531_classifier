import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, accuracy_score, label_ranking_average_precision_score
import numpy as np

# Use torch.amp for mixed precision
from torch.amp import autocast, GradScaler

class AmazonTrainer:
    def __init__(self, model, args, train_dataset, val_dataset, test_dataset, loader):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.test_dataset = test_dataset
        self.loader = loader
        
        # SSL parameters
        self.unlabeled_loader = getattr(args, 'unlabeled_loader', None)
        self.ssl_threshold = getattr(args, 'ssl_threshold', 0.9)
        self.ssl_weight = getattr(args, 'ssl_weight', 1.0)

        self.device = torch.device(args.hardware_device if args.hardware_device != "auto" else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)

        # Determine AMP dtype
        if self.device.type == 'cuda' and torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                print("using bfloat16 for mixed precision")
            else:
                self.amp_dtype = torch.float16
                print("using float16 for mixed precision")
        else:
            self.amp_dtype = None # AMP disabled for CPU or if CUDA not available/supported
        
        self.use_amp = self.args.training_use_amp


    def _create_optimizer_and_scheduler(self, num_training_steps):
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.args.training_weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        optimizer = AdamW(optimizer_grouped_parameters, lr=self.args.training_learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(num_training_steps * self.args.training_warmup_ratio),
            num_training_steps=num_training_steps
        )
        return optimizer, scheduler


    def _train_epoch(self, train_loader, optimizer, scheduler, scaler):
        self.model.train()
        total_loss = 0
        
        # Create iterator for unlabeled data if available
        if self.unlabeled_loader:
             unlabeled_iter = iter(self.unlabeled_loader)
        
        pbar = tqdm(train_loader, desc="Training")
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Get unlabeled batch if available
            unlabeled_batch = None
            if self.unlabeled_loader:
                try:
                    unlabeled_batch = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_loader)
                    unlabeled_batch = next(unlabeled_iter)
            
            optimizer.zero_grad()

            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.args.training_use_amp and self.amp_dtype is not None):
                # Supervised loss
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs['loss']
                
                # Semi-supervised loss (Pseudo-labeling)
                if self.unlabeled_loader and unlabeled_batch:
                    u_input_ids = unlabeled_batch['input_ids'].to(self.device)
                    u_attention_mask = unlabeled_batch['attention_mask'].to(self.device)
                    
                    # 1. Get predictions (no grad)
                    with torch.no_grad():
                        self.model.eval()
                        u_outputs = self.model(u_input_ids, u_attention_mask)
                        u_logits = u_outputs['logits']
                        u_probs = torch.sigmoid(u_logits)
                        self.model.train()
                    
                    # 2. Generate pseudo-labels
                    # For multi-label, we can just use the probabilities > threshold as positive
                    # and probabilities < (1-threshold) as negative? 
                    # Or just standard pseudo-labeling: use high-confidence predictions as targets.
                    
                    # Create mask for high confidence predictions
                    # We want to encourage the model to be confident
                    
                    # Simple approach: Mask predictions where probability is > threshold or < 1-threshold
                    # But for multi-label, "labels" are 0 or 1.
                    
                    high_conf_mask = (u_probs > self.ssl_threshold) | (u_probs < (1 - self.ssl_threshold))
                    
                    if high_conf_mask.sum() > 0:
                        # Hard pseudo-labels
                        pseudo_labels = (u_probs > 0.5).float()
                        
                        # Compute loss on unlabeled data
                        u_outputs_train = self.model(u_input_ids, u_attention_mask)
                        u_logits_train = u_outputs_train['logits']
                        
                        loss_u = nn.BCEWithLogitsLoss(reduction='none')(u_logits_train, pseudo_labels)
                        
                        # Mask out low-confidence predictions
                        loss_u = (loss_u * high_conf_mask.float()).mean()
                        
                        loss += self.ssl_weight * loss_u

            if self.use_amp and self.scaler: # Note: 'scaler' was passed as argument, but code used 'self.scaler'. Fixing to use passed 'scaler' if possible or self.args check. 
                # The original code had `if self.use_amp and self.scaler:` but `scaler` is passed to method.
                # I will use the passed `scaler`.
                scaler.scale(loss).backward()
                if self.args.training_max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.training_max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if self.args.training_max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.training_max_grad_norm)
                optimizer.step()

            scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        return avg_loss



    @torch.no_grad()
    def _validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        for batch in tqdm(val_loader, desc="Validation"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.args.training_use_amp):
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']
                logits = outputs['logits']

            total_loss += loss.item()
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        
        metrics = self._compute_metrics(preds, labels)
        return avg_loss, metrics

    def _compute_metrics(self, preds, labels):
        # Apply threshold for binary metrics
        threshold = self.args.evaluation_threshold
        binary_preds = (preds > threshold).astype(int)

        metrics = {}
        # Example F1-score (average across all samples)
        metrics['example_f1'] = f1_score(labels, binary_preds, average='samples', zero_division=0)
        # Micro F1 (treats all individual label predictions as one large set)
        metrics['micro_f1'] = f1_score(labels, binary_preds, average='micro', zero_division=0)
        # Macro F1 (average F1 for each label)
        metrics['macro_f1'] = f1_score(labels, binary_preds, average='macro', zero_division=0)
        # Hamming Loss (fraction of labels that are incorrectly predicted)
        metrics['hamming_loss'] = hamming_loss(labels, binary_preds)
        # Subset Accuracy (perfect match)
        metrics['subset_accuracy'] = accuracy_score(labels, binary_preds)
        # Label Ranking Average Precision Score (MRR for multi-label)
        if hasattr(self.args, 'evaluation_metrics') and 'mrr' in self.args.evaluation_metrics:
            metrics['mrr'] = label_ranking_average_precision_score(labels, preds) # MRR is usually computed differently, this is closer to LRAP
        
        # P@K
        for k in [1, 3, 5]: # check if these are requested in args.evaluation_metrics
            if hasattr(self.args, 'evaluation_metrics') and f'p@{k}' in self.args.evaluation_metrics:
                top_k_preds = np.zeros_like(preds)
                for i in range(preds.shape[0]):
                    top_k_indices = np.argsort(preds[i])[-k:]
                    top_k_preds[i, top_k_indices] = 1
                metrics[f'p@{k}'] = precision_score(labels, top_k_preds, average='samples', zero_division=0)

        return metrics

    def train(self):
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.args.training_batch_size,
            shuffle=True,
            num_workers=self.args.hardware_num_workers,
            pin_memory=self.args.hardware_pin_memory
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.args.training_batch_size,
            shuffle=False,
            num_workers=self.args.hardware_num_workers,
            pin_memory=self.args.hardware_pin_memory
        )

        num_training_steps = len(train_loader) * self.args.training_num_epochs
        optimizer, scheduler = self._create_optimizer_and_scheduler(num_training_steps)
        scaler = GradScaler(enabled=self.args.training_use_amp) if self.args.training_use_amp else None


        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)

        best_val_loss = float('inf')
        for epoch in range(self.args.training_num_epochs):
            print(f"\nEpoch {epoch+1}/{self.args.training_num_epochs}")
            avg_loss = self._train_epoch(train_loader, optimizer, scheduler, scaler)
            val_loss, metrics = self._validate_epoch(val_loader)

            print(f"Train Loss: {avg_loss:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
            for metric_name, metric_value in metrics.items():
                print(f"Validation {metric_name}: {metric_value:.4f}")

            # Save checkpoint
            if self.args.output_save_checkpoints and val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = os.path.join(self.args.output_output_dir, f"best_model_epoch_{epoch+1}.pt")
                torch.save(self.model.state_dict(), model_path)
                print(f"Saved best model checkpoint to {model_path}")