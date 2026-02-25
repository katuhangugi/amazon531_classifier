
"""
Analysis and visualization for model evaluation
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List, Tuple
from warnings import simplefilter

# Ignore some warnings for cleaner output
simplefilter(action='ignore', category=FutureWarning)

from src.dataset import Amazon531Dataset

class Analyzer:
    def __init__(self, model, id2label, device, output_dir="analysis_results"):
        self.model = model
        self.id2label = id2label
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def analyze_label_distribution(self, labels: np.ndarray):
        """Analyze and visualize label distribution"""
        label_counts = labels.sum(axis=0)
        
        # Sort by frequency
        sorted_indices = np.argsort(label_counts)[::-1]
        sorted_counts = label_counts[sorted_indices]
        
        plt.figure(figsize=(12, 6))
        plt.plot(range(len(sorted_counts)), sorted_counts)
        plt.yscale('log')
        plt.title('Label Frequency Distribution (Log Scale)')
        plt.xlabel('Label Rank')
        plt.ylabel('Frequency')
        plt.grid(True, which="both", ls="-", alpha=0.5)
        plt.savefig(os.path.join(self.output_dir, 'label_distribution.png'))
        plt.close()
        
        # Stats
        stats = {
            'num_labels': len(label_counts),
            'avg_per_doc': labels.sum(axis=1).mean(),
            'max_per_doc': labels.sum(axis=1).max(),
            'min_per_doc': labels.sum(axis=1).min(),
            'most_frequent': [(self.id2label[i], int(c)) for i, c in zip(sorted_indices[:10], sorted_counts[:10])]
        }
        
        with open(os.path.join(self.output_dir, 'label_stats.json'), 'w') as f:
            json.dump(stats, f, indent=2)
            
        return stats

    def analyze_predictions(self, data_loader: DataLoader):
        """Analyze model predictions"""
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        print("Running inference for analysis...")
        with torch.no_grad():
            for batch in tqdm(data_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                preds, probs = self.model.predict(input_ids, attention_mask)
                
                all_labels.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
                
        all_labels = np.concatenate(all_labels, axis=0)
        all_preds = np.concatenate(all_preds, axis=0)
        all_probs = np.concatenate(all_probs, axis=0)
        
        # Confidence Analysis
        # Histogram of probabilities for positive vs negative instances
        flat_probs = all_probs.flatten()
        flat_labels = all_labels.flatten()
        
        pos_probs = flat_probs[flat_labels == 1]
        neg_probs = flat_probs[flat_labels == 0]
        
        # Downsample for plotting if too large
        if len(neg_probs) > 100000:
            neg_probs = np.random.choice(neg_probs, 100000, replace=False)
            
        plt.figure(figsize=(10, 6))
        sns.histplot(pos_probs, color='green', label='Positive', bins=50, stat='density', alpha=0.5)
        sns.histplot(neg_probs, color='red', label='Negative', bins=50, stat='density', alpha=0.5)
        plt.title('Prediction Confidence Distribution')
        plt.xlabel('Probability')
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'confidence_dist.png'))
        plt.close()
        
        return {
            'mean_pos_conf': float(pos_probs.mean()),
            'mean_neg_conf': float(neg_probs.mean())
        }
