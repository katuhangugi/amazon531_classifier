
"""
Amazon-531 Dataset Loader and PyTorch Dataset
"""

import os
import re
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

class Amazon531Loader:
    """
    Loader for Amazon-531 dataset files:
    - corpus.txt: one document per line
    - doc2labels.txt: doc_id <space> label1,label2,...
    - labels.txt: one label name per line
    - label_hierarchy.txt: parent_label <space> child_label
    """
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.labels: List[str] = []
        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}
        self.hierarchy: Dict[int, List[int]] = defaultdict(list)
        self.parents: Dict[int, int] = {}
        self.label_levels: Dict[int, int] = {}
        
    def load_labels(self, filename: str = "labels.txt"):
        """
        Load label names from file
        Format: label_id <tab> label_name
        """
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {filename} not found in {self.data_dir}")
            return
            
        self.labels = []
        self.label2id = {}
        self.id2label = {}
        
        # Determine max ID to pre-allocate list or just use dictionary and convert to list later
        # Better to read into dict first
        temp_id2label = {}
        
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                parts = line.split(None, 1) # Split on whitespace
                if len(parts) >= 2 and parts[0].isdigit():
                    lid = int(parts[0])
                    name = parts[1]
                    temp_id2label[lid] = name
                else:
                    # Fallback for name-only format
                    lid = len(temp_id2label)
                    temp_id2label[lid] = line
                    
        # Sort by ID and create list
        max_id = max(temp_id2label.keys()) if temp_id2label else -1
        self.labels = [""] * (max_id + 1)
        for lid, name in temp_id2label.items():
            self.labels[lid] = name
            self.id2label[lid] = name
            self.label2id[name] = lid
            
    def load_hierarchy(self, filename: str = "label_hierarchy.txt"):
        """
        Load label hierarchy from file
        Format: parent_id <space> child_id
        """
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {filename} not found in {self.data_dir}")
            return
            
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        parent_id = int(parts[0])
                        child_id = int(parts[1])
                        
                        if parent_id in self.id2label and child_id in self.id2label:
                            self.hierarchy[parent_id].append(child_id)
                            self.parents[child_id] = parent_id
                    except ValueError:
                        continue
        
        self._compute_label_levels()

    def _compute_label_levels(self):
        """Compute level (depth) of each label in hierarchy"""
        for label_id in self.id2label:
            level = 0
            curr = label_id
            while curr in self.parents:
                level += 1
                curr = self.parents[curr]
            self.label_levels[label_id] = level

    def load_corpus(self, filename: str = "corpus.txt"):
        """
        Load corpus (documents) from file
        Format: one document per line
        """
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            print(f"Error: {filename} not found in {self.data_dir}")
            return []
            
        with open(path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f]

    def load_doc_labels(self, filename: str = "doc2labels.txt"):
        """
        Load document-label mappings
        Format: doc_id <tab> label_id1,label_id2,...
        """
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            print(f"Error: {filename} not found in {self.data_dir}")
            return {}
            
        doc_labels = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        doc_id = int(parts[0])
                        label_ids = []
                        for l in parts[1].split(','):
                            if l.isdigit():
                                lid = int(l)
                                if lid in self.id2label:
                                    label_ids.append(lid)
                        doc_labels[doc_id] = set(label_ids)
                    except ValueError:
                        continue
        return doc_labels

    def load_all(self):
        """
        Load all dataset files
        Returns:
            corpus: list of documents
            doc_labels: document to label mapping
            hierarchy: hierarchy structure
        """
        self.load_labels()
        self.load_hierarchy()
        corpus = self.load_corpus()
        doc_labels = self.load_doc_labels()
        
        self._print_statistics(corpus, doc_labels)
        
        return corpus, doc_labels, self.hierarchy

    def _print_statistics(self, corpus, doc_labels):
        """Print dataset statistics"""
        print(f"Dataset Statistics:")
        print(f"  Documents: {len(corpus)}")
        print(f"  Labels: {len(self.labels)}")
        print(f"  Hierarchy Edges: {sum(len(children) for children in self.hierarchy.values())}")
        print(f"  Labeled Documents: {len(doc_labels)}")

    def get_ancestors(self, label_id: int) -> Set[int]:
        """Get all ancestors of a label"""
        ancestors = set()
        curr = label_id
        while curr in self.parents:
            curr = self.parents[curr]
            ancestors.add(curr)
        return ancestors

    def get_descendants(self, label_id: int) -> Set[int]:
        """Get all descendants of a label"""
        descendants = set()
        stack = [label_id]
        while stack:
            curr = stack.pop()
            if curr in self.hierarchy:
                children = self.hierarchy[curr]
                for child in children:
                    descendants.add(child)
                    stack.append(child)
        return descendants

    def complete_labels(self, label_ids: Set[int]) -> Set[int]:
        """
        Complete label set by adding all ancestors
        This ensures hierarchy consistency
        """
        completed = set(label_ids)
        for label_id in label_ids:
            completed.update(self.get_ancestors(label_id))
        return completed
    
    @property
    def n_labels(self):
        return len(self.labels)


class Amazon531Dataset(Dataset):
    """PyTorch Dataset for Amazon-531"""
    
    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 512
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.FloatTensor(self.labels[idx])
        }

class UnlabeledDataset(Dataset):
    """PyTorch Dataset for Unlabeled Data"""
    
    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 512
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
