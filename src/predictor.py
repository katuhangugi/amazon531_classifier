
"""
Inference Logic
"""
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from src.model import EnhancedTextClassifier

class Predictor:
    def __init__(self, model_path: str, device: str = None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.id2label, self.label2id = self._load_model(model_path)
        self.tokenizer = self.model.tokenizer
        
    def _load_model(self, model_path: str):
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        label2id = checkpoint.get('label2id')
        id2label = checkpoint.get('id2label')
        
        # Determine num_labels from checkpoint or fallback
        if label2id:
            num_labels = len(label2id)
        else:
            # Fallback for older checkpoints or if not saved
            # Try to infer from model_state_dict if possible, specifically classifier.4.weight
            classifier_weight = checkpoint['model_state_dict']['classifier.4.weight']
            num_labels = classifier_weight.shape[0]
            
        model = EnhancedTextClassifier(
            model_name="microsoft/deberta-v3-base", # This might need to be parameterized if different models are used
            num_labels=num_labels
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model, id2label, label2id

    def predict(self, text: Union[str, List[str]], threshold: float = 0.5, top_k: Optional[int] = None):
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
            
        results = []
        
        # Batch processing could be added here for large lists, for now manual loop or simple batch
        # Let's do batch processing for efficiency
        
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            encoding = self.tokenizer(
                batch_texts,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                preds, probs = self.model.predict(input_ids, attention_mask, threshold, top_k)
                
            # Convert to readable format
            preds = preds.cpu().numpy()
            probs = probs.cpu().numpy()
            
            for j in range(len(batch_texts)):
                idx = i + j
                text_probs = probs[j]
                
                # Get indices where prob > threshold
                if top_k:
                    # Logic handled in model.predict for top_k selection but here we need valid indices
                    # Re-sort to get top sorted
                    sorted_indices = np.argsort(text_probs)[::-1][:top_k]
                else:
                    sorted_indices = np.where(text_probs > threshold)[0]
                    # Sort them by prob
                    sorted_indices = sorted_indices[np.argsort(text_probs[sorted_indices])[::-1]]
                
                result_labels = []
                for label_idx in sorted_indices:
                    prob = float(text_probs[label_idx])
                    if prob > threshold or top_k: # Respect threshold unless top_k forces it? 
                        # Usually top_k implies "give me k best", optionally filtered by threshold.
                        # model.predict logic for top_k was setting others to 0.
                        # Let's trust prob check.
                        
                        label_name = str(label_idx)
                        if self.id2label:
                            label_name = self.id2label.get(label_idx, str(label_idx))
                            
                        result_labels.append({"label": label_name, "probability": prob})
                
                results.append({
                    "text": batch_texts[j],
                    "predictions": result_labels
                })
                
        return results[0] if isinstance(text, str) else results
