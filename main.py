"""
Main Entry Point
"""
import argparse
import sys
import os
import torch
import numpy as np
import yaml # import yaml
import json

from src.model import EnhancedTextClassifier
from src.dataset import Amazon531Loader, Amazon531Dataset, UnlabeledDataset
from src.trainer import AmazonTrainer
from src.predictor import Predictor
from src.pretrain import UnsupervisedPretrainer

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_command(args):
    set_seed(args.experiment_seed) # Use experiment_seed from config
    
    # Load Data
    print(f"Loading data from {args.data_data_dir}")
    loader = Amazon531Loader(args.data_data_dir)
    corpus, doc_labels, hierarchy = loader.load_all()
    
    n_docs = len(corpus)
    n_labels = loader.n_labels
    print(f"Loaded {n_docs} documents and {n_labels} labels")
    
    # Prepare labels matrix
    print("Preparing label matrix...")
    labels_matrix = np.zeros((n_docs, n_labels), dtype=np.float32)
    for doc_id, label_ids in doc_labels.items():
        if doc_id < n_docs:
            completed = loader.complete_labels(label_ids)
            for label_id in completed:
                if label_id < n_labels:
                    labels_matrix[doc_id, label_id] = 1.0
                    
    # Split
    indices = np.arange(n_docs)
    np.random.shuffle(indices)
    
    test_size = int(args.data_test_size * n_docs) # Use args.data_test_size from config
    val_size = int(args.data_val_size * n_docs)   # Use args.data_val_size from config
    
    test_indices = indices[:test_size]
    val_indices = indices[test_size:test_size + val_size]
    train_indices = indices[test_size + val_size:]
    
    train_texts = [corpus[i] for i in train_indices]
    val_texts = [corpus[i] for i in val_indices]
    test_texts = [corpus[i] for i in test_indices]
    
    train_labels = labels_matrix[train_indices]
    val_labels = labels_matrix[val_indices]
    test_labels = labels_matrix[test_indices]
    
    print(f"Train/Val/Test sizes: {len(train_texts)}/{len(val_texts)}/{len(test_texts)}")
    
    # Model
    model = EnhancedTextClassifier(
        model_name=args.model_model_name,
        num_labels=n_labels,
        use_multi_scale=args.model_use_multi_scale, # Use args.model_use_multi_scale from config
        label_hierarchy=hierarchy # Pass hierarchy for specialized initialization/loss
    )
    
    # Datasets
    tokenizer = model.tokenizer
    train_dataset = Amazon531Dataset(train_texts, train_labels, tokenizer, args.data_max_length)
    val_dataset = Amazon531Dataset(val_texts, val_labels, tokenizer, args.data_max_length)
    test_dataset = Amazon531Dataset(test_texts, test_labels, tokenizer, args.data_max_length)
    
    # Unlabeled Dataset for Semi-Supervised Learning
    unlabeled_loader = None
    if getattr(args, 'use_semi_supervised', False):
        print("Initializing Semi-Supervised Learning with Unlabeled Data...")
        # Use the entire corpus as unlabeled data
        unlabeled_dataset = UnlabeledDataset(corpus, tokenizer, args.data_max_length)
        unlabeled_loader = torch.utils.data.DataLoader(
            unlabeled_dataset,
            batch_size=args.training_batch_size,
            shuffle=True,
            num_workers=args.hardware_num_workers,
            pin_memory=args.hardware_pin_memory,
             drop_last=True
        )
        print(f"Loaded {len(corpus)} unlabeled documents for SSL.")

    # Trainer
    trainer = AmazonTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        loader=loader,
             # Pass generic args which now contain ssl_threshold etc.
    )
    
    # Manually inject unlabeled_loader if it exists
    if unlabeled_loader:
        trainer.unlabeled_loader = unlabeled_loader
    
    trainer.train()

def train_unsupervised_command(args):
    """Run unsupervised MLM pre-training"""
    print(f"Loading corpus from {args.data_data_dir}")
    loader = Amazon531Loader(args.data_data_dir)
    # Only load corpus for unsupervised training
    corpus = loader.load_corpus()
    
    print(f"Loaded {len(corpus)} documents for unsupervised training.")
    
    pretrainer = UnsupervisedPretrainer(
        model_name=args.model_model_name, # Use args.model_model_name
        device=args.hardware_device if args.hardware_device != "auto" else ('cuda' if torch.cuda.is_available() else 'cpu'), # Pass device to pretrainer
        output_dir=args.output_output_dir
    )
    
    save_path = pretrainer.pretrain_mlm(
        texts=corpus,
        num_epochs=args.training_num_epochs, # Use training_num_epochs
        batch_size=args.training_batch_size, # Use training_batch_size
        learning_rate=args.training_learning_rate, # Use training_learning_rate
        max_length=args.data_max_length, # Use data_max_length
        use_amp=args.training_use_amp, # Use training_use_amp
        max_grad_norm=args.training_max_grad_norm # Pass max_grad_norm
    )
    return save_path

def predict_command(args):
    predictor = Predictor(args.predict_model_path) # Use predict_model_path
    
    if args.predict_text: # Use predict_text
        result = predictor.predict(args.predict_text, args.evaluation_threshold, args.evaluation_top_k)
        print(json.dumps(result, indent=2))
        
    elif args.predict_input_file: # Use predict_input_file
        with open(args.predict_input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
            
        print(f"Predicting {len(texts)} texts...")
        results = predictor.predict(texts, args.evaluation_threshold, args.evaluation_top_k)
        
        with open(args.output_predictions_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {args.output_predictions_file}")


def main():
    parser = argparse.ArgumentParser(description="Amazon-531 Classifier CLI")
    
    # Load default configurations from config.yaml
    config_path = 'config.yaml'
    default_config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
            # Flatten config for easier argparse default handling
            for k, v in config_data.items():
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        default_config[f"{k}_{sub_k}"] = sub_v
                else:
                    default_config[k] = v

    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train Parser
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--mode', type=str, 
                              default=default_config.get('training_mode', 'supervised'), 
                              choices=['supervised', 'unsupervised', 'sequential'], 
                              help='Training mode')
    train_parser.add_argument('--data_data_dir', type=str, # Corrected argument name
                              default=default_config.get('data_data_dir', '/teamspace/studios/this_studio/data'))
    train_parser.add_argument('--output_output_dir', type=str, # Corrected argument name
                              default=default_config.get('output_output_dir', './models'))
    train_parser.add_argument('--model_model_name', type=str, # Corrected argument name
                              default=default_config.get('model_model_name', 'microsoft/deberta-v3-base'))
    train_parser.add_argument('--data_max_length', type=int, # Corrected argument name
                              default=default_config.get('data_max_length', 531)) # Corrected default to 531 from config
    train_parser.add_argument('--training_batch_size', type=int, # Corrected argument name
                              default=default_config.get('training_batch_size', 32)) # Corrected default to 32 from config
    train_parser.add_argument('--training_num_epochs', type=int, # Corrected argument name
                              default=default_config.get('training_num_epochs', 10))
    train_parser.add_argument('--training_learning_rate', type=float, # Corrected argument name
                              default=default_config.get('training_learning_rate', 2.0e-5)) # Corrected default
    train_parser.add_argument('--training_weight_decay', type=float, # Corrected argument name
                              default=default_config.get('training_weight_decay', 0.01))
    train_parser.add_argument('--training_warmup_ratio', type=float, # Corrected argument name
                              default=default_config.get('training_warmup_ratio', 0.1))
    train_parser.add_argument('--training_use_amp', action='store_true', # Corrected argument name
                              default=default_config.get('training_use_amp', False)) # Default to False if not explicitly in config
    train_parser.add_argument('--experiment_seed', type=int, # Corrected argument name
                              default=default_config.get('experiment_seed', 42))
    train_parser.add_argument('--data_test_size', type=float, # Corrected argument name
                              default=default_config.get('data_test_size', 0.1))
    train_parser.add_argument('--data_val_size', type=float, # Corrected argument name
                              default=default_config.get('data_val_size', 0.1))
    train_parser.add_argument('--model_use_multi_scale', action='store_true', # Corrected argument name
                              default=default_config.get('model_use_multi_scale', False)) 
    train_parser.add_argument('--hardware_device', type=str, # Added hardware_device
                              default=default_config.get('hardware_device', 'auto'))
    train_parser.add_argument('--output_save_checkpoints', action='store_true', # Added save_checkpoints
                              default=default_config.get('output_save_checkpoints', False))
    train_parser.add_argument('--training_max_grad_norm', type=float,
                              default=default_config.get('training_max_grad_norm', 1.0))
    train_parser.add_argument('--hardware_num_workers', type=int,
                              default=default_config.get('hardware_num_workers', 4))
    train_parser.add_argument('--hardware_pin_memory', action='store_true',
                              default=default_config.get('hardware_pin_memory', True))
    train_parser.add_argument('--evaluation_threshold', type=float,
                              default=default_config.get('evaluation_threshold', 0.5))
    train_parser.add_argument('--evaluation_top_k', type=int,
                              default=default_config.get('evaluation_top_k', None))
    train_parser.add_argument('--training_gradient_accumulation_steps', type=int, # added
                              default=default_config.get('training_gradient_accumulation_steps', 1)) # added
    train_parser.add_argument('--training_label_smoothing', type=float, # added
                              default=default_config.get('training_label_smoothing', 0.0)) # added
    train_parser.add_argument('--training_dropout', type=float, # added
                              default=default_config.get('training_dropout', 0.3)) # added
    
    # Semi-Supervised Learning Arguments
    train_parser.add_argument('--use_semi_supervised', action='store_true',
                              help='Enable semi-supervised learning with pseudo-labeling')
    train_parser.add_argument('--ssl_threshold', type=float, default=0.7,
                              help='Confidence threshold for pseudo-labeling')
    train_parser.add_argument('--ssl_weight', type=float, default=1.0,
                              help='Weight for consistency loss')


    # Predict Parser
    predict_parser = subparsers.add_parser('predict', help='Run inference')
    predict_parser.add_argument('--predict_model_path', type=str, required=True) # Corrected argument name
    predict_parser.add_argument('--predict_text', type=str, help='Single text to predict') # Corrected argument name
    predict_parser.add_argument('--predict_input_file', type=str, help='Input file with texts') # Corrected argument name
    predict_parser.add_argument('--output_predictions_file', type=str, # Corrected argument name
                                default=default_config.get('output_predictions_file', 'predictions.json')) # Corrected default
    predict_parser.add_argument('--evaluation_threshold', type=float, # Corrected argument name
                                default=default_config.get('evaluation_threshold', 0.5))
    predict_parser.add_argument('--evaluation_top_k', type=int, # Corrected argument name
                                default=default_config.get('evaluation_top_k', None))
    
    args = parser.parse_args()
    
    if args.command == 'train':
        # Flattened args are available, but trainer/pretrainer expect some grouped args.
        # Create a new object to hold the grouped args for trainer/pretrainer for clarity.
        class GroupedArgs:
            pass
        
        grouped_args = GroupedArgs()
        for k, v in default_config.items():
            setattr(grouped_args, k, v)
        for k, v in vars(args).items():
            if k not in ['command', 'mode']: # Exclude command and mode from overwriting grouped_args
                 setattr(grouped_args, k, v)

        # Update specific args for train_command and train_unsupervised_command
        # If command line args were provided, they should override the default_config values
        if args.mode == 'supervised':
            train_command(grouped_args)
        elif args.mode == 'unsupervised':
            train_unsupervised_command(grouped_args)
        elif args.mode == 'sequential':
            print("\n" + "="*60)
            print(">>> STEP 1: Unsupervised Pre-training (Masked Language Modeling)")
            print("="*60)
            pretrained_path = train_unsupervised_command(grouped_args) # Use grouped_args
            
            print(f"\n✅ Pre-training complete. Model saved to: {pretrained_path}")
            print("\n" + "="*60)
            print(">>> STEP 2: Supervised Fine-tuning (Classification)")
            print(f"Initializing model from pre-trained weights at {pretrained_path}")
            print("="*60)
            
            # Update args to point to the newly trained model
            grouped_args.model_model_name = pretrained_path # Update model_model_name
            train_command(grouped_args) # Use grouped_args
    elif args.command == 'predict':
        predict_command(args)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()