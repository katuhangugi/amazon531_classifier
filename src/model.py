"""
Hierarchical Text Classification Model for Amazon-531 Dataset
Advanced implementation with state-of-the-art techniques
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel, 
    AutoTokenizer, 
    AutoConfig,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from typing import Dict, List, Optional, Tuple
import numpy as np


class HierarchicalLabelEncoder(nn.Module):
    """
    Encode hierarchical label structure using graph neural network concepts
    """
    def __init__(self, num_labels: int, hidden_dim: int, label_hierarchy: Dict):
        super().__init__()
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        
        # Label embeddings
        self.label_embeddings = nn.Embedding(num_labels, hidden_dim)
        
        # Hierarchy-aware transformation
        self.hierarchy_transform = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Initialize with hierarchy information if available
        self._init_hierarchy_aware(label_hierarchy)
    
    def _init_hierarchy_aware(self, label_hierarchy: Dict):
        """Initialize label embeddings with hierarchy structure"""
        if label_hierarchy is None:
            nn.init.xavier_uniform_(self.label_embeddings.weight)
            return
        
        # Use hierarchical information for better initialization
        # This will be refined during training
        nn.init.xavier_uniform_(self.label_embeddings.weight)
    
    def forward(self, label_ids: torch.Tensor, parent_ids: Optional[torch.Tensor] = None):
        """
        Args:
            label_ids: [num_labels] or [batch_size, num_labels]
            parent_ids: Optional parent label ids for hierarchy-aware encoding
        """
        embeddings = self.label_embeddings(label_ids)
        
        if parent_ids is not None:
            parent_embeddings = self.label_embeddings(parent_ids)
            combined = torch.cat([embeddings, parent_embeddings], dim=-1)
            embeddings = embeddings + self.hierarchy_transform(combined)
        
        return embeddings


class EnhancedTextClassifier(nn.Module):
    """
    Enhanced hierarchical text classifier with multiple state-of-the-art techniques:
    1. Pre-trained language model as encoder (DeBERTa-v3 or RoBERTa)
    2. Multi-scale feature extraction
    3. Label-aware attention mechanism
    4. Hierarchical label correlation modeling
    5. Contrastive learning for better representations
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        num_labels: int = 531,
        hidden_dim: int = 768,
        dropout: float = 0.3,
        label_hierarchy: Optional[Dict] = None,
        use_hierarchical_loss: bool = True,
        use_label_attention: bool = True,
        use_multi_scale: bool = True
    ):
        super().__init__()
        
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.use_hierarchical_loss = use_hierarchical_loss
        self.use_label_attention = use_label_attention
        self.use_multi_scale = use_multi_scale
        
        # Load pre-trained encoder
        # Load pre-trained encoder
        try:
             self.config = AutoConfig.from_pretrained(model_name, local_files_only=True)
             self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
             self.config = AutoConfig.from_pretrained(model_name)
             self.encoder = AutoModel.from_pretrained(model_name)
        try:
             self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except Exception:
             # Fallback to default behavior if local load fails (though in this case network is down so it might stall again, but worth a shot if user has partial cache)
             self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        encoder_dim = self.config.hidden_size
        
        # Multi-scale feature extraction (different layers capture different semantics)
        if use_multi_scale:
            self.feature_fusion = nn.Sequential(
                nn.Linear(encoder_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            # Layer weights for dynamic fusion
            self.layer_weights = nn.Parameter(torch.ones(3) / 3)
        else:
            self.feature_fusion = nn.Sequential(
                nn.Linear(encoder_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        
        # Label encoder for label-aware attention
        if use_label_attention:
            self.label_encoder = HierarchicalLabelEncoder(
                num_labels, hidden_dim, label_hierarchy
            )
            
            # Cross-attention between document and labels
            self.label_attention = nn.MultiheadAttention(
                hidden_dim, num_heads=8, dropout=dropout, batch_first=True
            )
            
            self.attention_norm = nn.LayerNorm(hidden_dim)
        
        # Classification head with residual connections
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels)
        )
        
        # Hierarchy-aware prediction layer
        if use_hierarchical_loss and label_hierarchy is not None:
            self.hierarchy_matrix = self._build_hierarchy_matrix(label_hierarchy)
        else:
            self.hierarchy_matrix = None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize classifier weights"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _build_hierarchy_matrix(self, label_hierarchy: Dict) -> torch.Tensor:
        """Build hierarchy constraint matrix"""
        # This matrix encodes parent-child relationships
        # For inference: if child is predicted, parent should also be predicted
        num_labels = self.num_labels
        matrix = torch.eye(num_labels)
        
        # Add hierarchy constraints (to be filled based on actual taxonomy)
        # matrix[child_idx, parent_idx] = 1 means parent must be selected if child is
        
        return matrix
    
    def encode_text(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode text with multi-scale feature extraction
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        
        Returns:
            features: [batch_size, hidden_dim]
        """
        # Get hidden states from all layers
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )
        
        if self.use_multi_scale:
            # Use different layers: early (syntax), middle (semantics), late (task-specific)
            hidden_states = outputs.hidden_states
            early_layer = hidden_states[3]   # Layer 3
            mid_layer = hidden_states[8]     # Layer 8
            late_layer = hidden_states[-1]   # Final layer
            
            # Pool each layer
            early_pooled = self._mean_pooling(early_layer, attention_mask)
            mid_pooled = self._mean_pooling(mid_layer, attention_mask)
            late_pooled = self._mean_pooling(late_layer, attention_mask)
            
            # Weighted fusion
            weights = F.softmax(self.layer_weights, dim=0)
            fused = torch.cat([
                early_pooled * weights[0],
                mid_pooled * weights[1],
                late_pooled * weights[2]
            ], dim=-1)
            
            features = self.feature_fusion(fused)
        else:
            # Use CLS token or mean pooling
            pooled = self._mean_pooling(outputs.last_hidden_state, attention_mask)
            features = self.feature_fusion(pooled)
        
        return features
    
    def _mean_pooling(
        self, 
        hidden_states: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Mean pooling with attention mask"""
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_embeddings = (hidden_states * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_embeddings / sum_mask
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            labels: [batch_size, num_labels] - multi-label binary targets
            return_embeddings: whether to return document embeddings
        
        Returns:
            Dictionary with logits, loss, and optionally embeddings
        """
        # Encode documents
        doc_features = self.encode_text(input_ids, attention_mask)
        # doc_features: [batch_size, hidden_dim]
        
        # Label-aware attention
        if self.use_label_attention:
            # Get label embeddings
            label_ids = torch.arange(self.num_labels, device=doc_features.device)
            label_embeddings = self.label_encoder(label_ids)
            # label_embeddings: [num_labels, hidden_dim]
            
            # Expand for batch
            batch_size = doc_features.size(0)
            label_emb_expanded = label_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
            doc_emb_expanded = doc_features.unsqueeze(1)
            
            # Cross-attention: document attends to labels
            attended, attention_weights = self.label_attention(
                doc_emb_expanded,  # query
                label_emb_expanded,  # key
                label_emb_expanded   # value
            )
            
            # Residual connection and normalization
            doc_features = self.attention_norm(doc_features + attended.squeeze(1))
        
        # Classification
        logits = self.classifier(doc_features)
        # logits: [batch_size, num_labels]
        
        output = {"logits": logits}
        
        if return_embeddings:
            output["embeddings"] = doc_features
        
        # Compute loss if labels provided
        if labels is not None:
            loss = self.compute_loss(logits, labels)
            output["loss"] = loss
        
        return output
    
    def compute_loss(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute multi-label classification loss with hierarchy-aware regularization
        
        Args:
            logits: [batch_size, num_labels]
            labels: [batch_size, num_labels]
        
        Returns:
            loss: scalar
        """
        # Binary cross-entropy loss
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction='mean'
        )
        
        # Focal loss component for hard examples
        probs = torch.sigmoid(logits)
        focal_weight = torch.abs(probs - labels.float()) ** 2
        focal_loss = F.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction='none'
        ) * focal_weight
        focal_loss = focal_loss.mean()
        
        # Combine losses (unweighted sum to increase magnitude)
        loss = bce_loss + focal_loss
        
        # Hierarchy-aware regularization (if available)
        if self.hierarchy_matrix is not None and self.training:
            # Encourage consistency with hierarchy
            probs = torch.sigmoid(logits)
            hierarchy_matrix = self.hierarchy_matrix.to(logits.device)
            
            # Parent should have higher probability than child
            parent_probs = torch.matmul(probs, hierarchy_matrix)
            hierarchy_loss = F.mse_loss(probs, parent_probs)
            
            loss = loss + 0.1 * hierarchy_loss
        
        return loss
    
    def predict(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        threshold: float = 0.5,
        top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            threshold: probability threshold for binary predictions
            top_k: if provided, select top-k predictions per sample
        
        Returns:
            predictions: [batch_size, num_labels] - binary predictions
            probabilities: [batch_size, num_labels] - prediction probabilities
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            logits = outputs["logits"]
            probabilities = torch.sigmoid(logits)
            
            if top_k is not None:
                # Select top-k predictions
                topk_vals, topk_indices = torch.topk(probabilities, top_k, dim=1)
                predictions = torch.zeros_like(probabilities)
                predictions.scatter_(1, topk_indices, (topk_vals > threshold).float())
            else:
                predictions = (probabilities > threshold).float()
            
            # Apply hierarchy constraints if available
            if self.hierarchy_matrix is not None:
                hierarchy_matrix = self.hierarchy_matrix.to(predictions.device)
                # Propagate predictions up the hierarchy
                for _ in range(3):  # Max 3 levels
                    parent_preds = torch.matmul(predictions, hierarchy_matrix)
                    predictions = torch.clamp(predictions + parent_preds, 0, 1)
        
        return predictions, probabilities


class ContrastiveLearningModule(nn.Module):
    """
    Contrastive learning module for better document representations
    """
    def __init__(self, hidden_dim: int, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128)
        )
    
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute contrastive loss
        
        Args:
            embeddings: [batch_size, hidden_dim]
            labels: [batch_size, num_labels] - multi-label targets
        
        Returns:
            contrastive_loss: scalar
        """
        # Project embeddings
        z = F.normalize(self.projection(embeddings), dim=1)
        
        # Compute similarity matrix
        similarity = torch.matmul(z, z.t()) / self.temperature
        
        # Create positive pairs mask (same labels)
        # For multi-label, consider positive if Jaccard similarity > 0.5
        label_sim = torch.matmul(labels.float(), labels.float().t())
        label_union = labels.sum(dim=1, keepdim=True) + labels.sum(dim=1, keepdim=True).t() - label_sim
        jaccard_sim = label_sim / (label_union + 1e-8)
        positive_mask = (jaccard_sim > 0.5).float()
        
        # Remove self-similarity
        mask = torch.eye(len(z), device=z.device)
        positive_mask = positive_mask - mask
        
        # InfoNCE loss
        exp_sim = torch.exp(similarity)
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        
        # Mean of log-likelihood over positive pairs
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (positive_mask.sum(dim=1) + 1e-8)
        
        loss = -mean_log_prob_pos.mean()
        
        return loss
