# -*- coding: utf-8 -*-
"""
Clustering Pipeline for 5-Fold Cross-Validation
================================================
This script runs comprehensive clustering experiments on each fold's training data:
- 2 feature types (full vs hematology)
- 2 space types (original vs latent with AE dimension search)
- 6 clustering algorithms (KMeans, DBSCAN, GMM, Hierarchical, MeanShift, Spectral)

Total: 5 folds × (2 × 2 × 6) = 120 experiments

Author: Adapted for TIME model project
Date: 2026-01-05
"""

import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, pairwise_distances
import os
import warnings
import sys
import logging
import time

# Suppress warnings
warnings.filterwarnings("ignore")

# Add project utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.util import analyze_dataframe_columns

# =============================================================================
# 0. Path Configuration
# =============================================================================
DATA_DIR = '/home/yangxiwen/tmp/TBME/data/imputed_data/mean'
OUTPUT_DIR = '/home/yangxiwen/tmp/TBME/results/cluster_analysis'
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
N_FOLDS = 5

# Original data path for feature type analysis
ORIGINAL_DATA_PATH = '/home/yangxiwen/tmp/TBME/data/IDH_data_pre_dialysis_only.csv'

# Excluded columns
EXCLUDE_COLS = ['hypotension', 'Patient ID', 'St1atistical time']

# Global feature type information (will be set in main)
COLUMN_TYPES = None
FULL_FEATURE_NAMES = None


def setup_logging(experiment_name):
    """
    Configure logging to both console and file
    """
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_filename = f"{experiment_name}_{timestamp}.log"
    log_path = os.path.join(LOG_DIR, log_filename)

    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Clear previous handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # File Handler
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    return logger, log_path


# =============================================================================
# 1. Constants and Configuration
# =============================================================================

# Hematology features (blood-related features)
# Include both original features and their missing indicators
HEMATOLOGY_FEATURES_ORIGINAL = [
    'White blood cell count', 'Erythrocyte count', 'Hemoglobin', 'Erythrocyte pressure',
    'Mean erythrocyte volume', 'Mean hemoglobin volume', 'Mean hemoglobin concentration',
    'Platelet count', 'Lymphocytes (%)', 'Monocytes (%)', 'Neutrophils (%)',
    'Eosinophils (%)', 'Basophils (%)', 'Lymphocytes', 'Monocytes', 'Neutrophils',
    'Eosinophils', 'Basophils', 'Erythrocyte distribution width', 'Platelet distribution width',
    'Mean platelet volume', 'Ratio of large platelets', 'Platelet compaction'
]

# Generate missing indicator column names
HEMATOLOGY_FEATURES_MISSING = [f"{feat}_missing" for feat in HEMATOLOGY_FEATURES_ORIGINAL]

# Combine original and missing features
HEMATOLOGY_FEATURES = HEMATOLOGY_FEATURES_ORIGINAL + HEMATOLOGY_FEATURES_MISSING

# Autoencoder latent dimension search space
LATENT_DIM_CANDIDATES = [2, 4, 8, 16, 32, 64, 128]


# =============================================================================
# 2. PyTorch Autoencoder
# =============================================================================

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


def get_device():
    """Get available device (GPU if available, else CPU)"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_autoencoder(X_data, input_dim, latent_dim, epochs=50, batch_size=64, lr=1e-3):
    """
    Train Autoencoder and return model and latent features
    """
    device = get_device()
    model = Autoencoder(input_dim, latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Convert to Tensor
    dataset = TensorDataset(torch.FloatTensor(X_data))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for batch in dataloader:
            inputs = batch[0].to(device)
            optimizer.zero_grad()
            outputs, _ = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        # Get latent features for all data
        _, latent_features = model(torch.FloatTensor(X_data).to(device))

    return model, latent_features.cpu().numpy()


# =============================================================================
# 3. Core Evaluation Metrics
# =============================================================================

def calculate_dunn_index(X, labels):
    """
    Calculate Dunn Index
    """
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != -1]

    if len(unique_labels) < 2:
        return 0.0

    # 1. Calculate maximum intra-cluster distance
    max_intra_dist = 0.0
    for label in unique_labels:
        cluster_points = X[labels == label]
        if len(cluster_points) > 1:
            if len(cluster_points) > 5000:
                idx = np.random.choice(len(cluster_points), 5000, replace=False)
                dists = pairwise_distances(cluster_points[idx])
            else:
                dists = pairwise_distances(cluster_points)
            current_max = np.max(dists)
            if current_max > max_intra_dist:
                max_intra_dist = current_max

    if max_intra_dist == 0:
        return 0.0

    # 2. Calculate minimum inter-cluster distance
    centroids = np.array([X[labels == l].mean(axis=0) for l in unique_labels])
    centroid_dists = pairwise_distances(centroids)
    np.fill_diagonal(centroid_dists, np.inf)
    min_inter_dist = np.min(centroid_dists)

    return min_inter_dist / max_intra_dist


def calculate_composite_score(s, ch, db, dunn):
    """
    Score = S + log10(log10(CH + 1) + 1) - log10(DB + 1) + Dunn
    """
    ch = max(0, ch)
    db = max(0, db)
    term_ch = np.log10(np.log10(ch + 1) + 1)
    term_db = np.log10(db + 1)
    score = s + term_ch - term_db + dunn
    return score


# =============================================================================
# 4. Clustering Models and Training
# =============================================================================

def get_clustering_model(algo_name, params):
    if algo_name == 'KMeans':
        return KMeans(**params, random_state=42, n_init=10)
    elif algo_name == 'DBSCAN':
        return DBSCAN(**params)
    elif algo_name == 'GMM':
        return GaussianMixture(**params, random_state=42)
    elif algo_name == 'Hierarchical':
        return AgglomerativeClustering(**params)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")


def run_clustering_experiment(data_path, feature_type, space_type, algo_name, column_types, full_feature_names):
    """
    Run clustering experiment with AE dimension search and clustering parameter search

    Args:
        data_path: Path to fold data
        feature_type: 'full' or 'hematology'
        space_type: 'original' or 'latent'
        algo_name: Clustering algorithm name
        column_types: List of feature types from original data
        full_feature_names: List of all feature names from original data

    Returns: best_metrics, best_params, best_model_state_dict
    """
    if not os.path.exists(data_path):
        logging.warning(f"File not found: {data_path}")
        return None, None, None

    df = pd.read_csv(data_path)

    # Remove excluded columns
    df_features = df.drop(columns=[col for col in EXCLUDE_COLS if col in df.columns], errors='ignore')

    # 1. Feature selection
    if feature_type == 'hematology':
        # Hematology features: original (continuous) + missing indicators (categorical)
        cols = [c for c in HEMATOLOGY_FEATURES if c in df_features.columns]
        if not cols:
            logging.warning(f"No hematology features found in {data_path}")
            return None, None, None
        X = df_features[cols].values

        # Identify which are original features (continuous) and which are missing indicators (categorical)
        continuous_indices = [i for i, col in enumerate(cols)
                             if not col.endswith('_missing')]
        categorical_indices = [i for i, col in enumerate(cols)
                              if col.endswith('_missing')]

        logging.info(f"  Feature type: hematology ({len(cols)} features total)")
        logging.info(f"    Original blood features (continuous): {len(continuous_indices)}")
        logging.info(f"    Missing indicators (categorical): {len(categorical_indices)}")

        # Standardize only continuous (original) features
        X_scaled = X.copy()
        if len(continuous_indices) > 0:
            scaler = StandardScaler()
            X_scaled[:, continuous_indices] = scaler.fit_transform(X[:, continuous_indices])
            logging.info(f"    Normalized {len(continuous_indices)} continuous features")

        # Missing indicators remain unchanged (0/1 binary)
        if len(categorical_indices) > 0:
            logging.info(f"    Kept {len(categorical_indices)} missing indicators unchanged")

    else:  # full
        # Use all features and apply selective normalization
        X = df_features.select_dtypes(include=[np.number]).values
        feature_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()

        # Map current features to column_types
        # Ensure column_types matches the features in the imputed data
        if len(column_types) != len(feature_cols):
            logging.warning(f"Feature count mismatch: {len(feature_cols)} in data vs {len(column_types)} in types")
            # Use all features as continuous if mismatch
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            # Identify continuous and categorical indices
            continuous_indices = [i for i, col_type in enumerate(column_types) if col_type == 'continuous']
            categorical_indices = [i for i, col_type in enumerate(column_types) if col_type == 'categorical']

            logging.info(f"  Feature type: full ({len(feature_cols)} features)")
            logging.info(f"    Continuous: {len(continuous_indices)}, Categorical: {len(categorical_indices)}")

            # Standardize only continuous features
            X_scaled = X.copy()
            if len(continuous_indices) > 0:
                scaler = StandardScaler()
                X_scaled[:, continuous_indices] = scaler.fit_transform(X[:, continuous_indices])
                logging.info(f"    Normalized {len(continuous_indices)} continuous features")

            # Categorical features remain unchanged
            if len(categorical_indices) > 0:
                logging.info(f"    Kept {len(categorical_indices)} categorical features unchanged")

    total_samples = X_scaled.shape[0]

    # 3. Determine outer loop (Latent Dim search or single Original)
    if space_type == 'latent':
        dim_search_space = LATENT_DIM_CANDIDATES
    else:
        dim_search_space = [None]  # Original space doesn't need dimension search

    best_fold_score = -float('inf')
    best_fold_metrics = {}
    best_fold_params = {}
    best_model_state = None  # For saving best AE weights

    # --- Outer loop: Space dimension ---
    for latent_dim in dim_search_space:

        # 3.1 Space transformation
        current_model = None
        if space_type == 'latent':
            # Train AE
            current_model, X_processed = train_autoencoder(
                X_scaled,
                input_dim=X_scaled.shape[1],
                latent_dim=latent_dim
            )
        else:
            X_processed = X_scaled

        # 3.2 Define clustering hyperparameter grid
        param_grid = []
        if algo_name == 'KMeans':
            param_grid = [{'n_clusters': k} for k in range(2, 11)]
        elif algo_name == 'DBSCAN':
            param_grid = [{'eps': eps, 'min_samples': ms}
                         for eps in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
                         for ms in [5, 10, 20]]
        elif algo_name == 'GMM':
            param_grid = [{'n_components': k, 'covariance_type': 'full'} for k in range(2, 11)]
        elif algo_name == 'Hierarchical':
            param_grid = [{'n_clusters': k, 'linkage': 'ward'} for k in range(2, 11)]

        # --- Inner loop: Clustering parameters ---
        for params in param_grid:
            try:
                model = get_clustering_model(algo_name, params)
                labels = model.fit_predict(X_processed)

                unique_labels, counts = np.unique(labels, return_counts=True)

                # Constraint checking
                if -1 in unique_labels:
                    valid_mask = unique_labels != -1
                    valid_labels = unique_labels[valid_mask]
                    valid_counts = counts[valid_mask]
                else:
                    valid_labels = unique_labels
                    valid_counts = counts

                if len(valid_labels) < 2:
                    continue

                min_ratio = np.min(valid_counts) / total_samples
                if min_ratio < 0.10:
                    continue

                # Calculate metrics
                sc = silhouette_score(X_processed, labels)
                ch = calinski_harabasz_score(X_processed, labels)
                db = davies_bouldin_score(X_processed, labels)
                di = calculate_dunn_index(X_processed, labels)

                current_score = calculate_composite_score(sc, ch, db, di)

                # Update best result for current fold
                if current_score > best_fold_score:
                    best_fold_score = current_score
                    best_fold_metrics = {'SC': sc, 'CH': ch, 'DB': db, 'DI': di, 'Score': current_score}

                    # Record parameters: if latent, need to record latent_dim
                    final_params = params.copy()
                    if space_type == 'latent':
                        final_params['latent_dim'] = latent_dim

                    best_fold_params = final_params

                    # If latent mode, save current best model weights
                    if current_model is not None:
                        best_model_state = current_model.state_dict()

            except Exception as e:
                continue

    return best_fold_metrics, best_fold_params, best_model_state


# =============================================================================
# 5. Result Saving
# =============================================================================

def save_result_row(file_path, feature, space, algo, fold_name, metrics, params):
    result_row = [
        feature,
        space,
        algo,
        fold_name,
        f"{metrics['SC']:.6f}",
        f"{metrics['CH']:.6f}",
        f"{metrics['DB']:.6f}",
        f"{metrics['DI']:.6f}",
        f"{metrics['Score']:.6f}",
        str(params).replace(',', ';')
    ]
    df_res = pd.DataFrame([result_row])
    if not os.path.exists(file_path):
        df_res.to_csv(file_path, index=False, header=False)
    else:
        df_res.to_csv(file_path, mode='w', header=False, index=False)


# =============================================================================
# 6. Main Entry Point
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=None,
                       help='Specific fold to run (0-4). If None, run all folds.')
    args = parser.parse_args()

    # =============================================================================
    # Step 0: Analyze feature types from original data (before imputation)
    # =============================================================================
    print("\n" + "="*80)
    print("Step 0: Analyzing feature types from original data")
    print("="*80)

    if not os.path.exists(ORIGINAL_DATA_PATH):
        print(f"ERROR: Original data file not found: {ORIGINAL_DATA_PATH}")
        sys.exit(1)

    print(f"Loading original data from: {ORIGINAL_DATA_PATH}")
    df_original = pd.read_csv(ORIGINAL_DATA_PATH)

    # Extract features (exclude first 2 columns and last column, same as SHAP script)
    df_features = df_original.iloc[:, 2:-1]
    print(f"Original data shape: {df_original.shape}")
    print(f"Features for analysis shape: {df_features.shape}")

    # Analyze column types
    column_types, categorical_counts = analyze_dataframe_columns(df_features)

    print(f"\nFeature type analysis:")
    print(f"  Total features: {len(column_types)}")
    print(f"  Continuous features: {sum(1 for t in column_types if t == 'continuous')}")
    print(f"  Categorical features: {sum(1 for t in column_types if t == 'categorical')}")
    print(f"  Categorical feature indices and counts: {categorical_counts}")

    # Store globally
    COLUMN_TYPES = column_types
    FULL_FEATURE_NAMES = df_features.columns.tolist()

    # Ensure output directories exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Define all experiment combinations
    feature_types = ['full', 'hematology']
    space_types = ['original', 'latent']
    algorithms = ['KMeans', 'DBSCAN', 'Hierarchical', 'GMM']

    experiments_per_fold = len(feature_types) * len(space_types) * len(algorithms)

    # Determine which folds to run
    if args.fold is not None:
        fold_list = [args.fold]
        print(f"\n{'='*80}")
        print(f"Running clustering experiments for Fold {args.fold} only")
        print(f"{'='*80}")
    else:
        fold_list = list(range(N_FOLDS))
        print(f"\n{'='*80}")
        print(f"Running clustering experiments for all {N_FOLDS} folds")
        print(f"{'='*80}")

    total_experiments = len(fold_list) * experiments_per_fold
    print(f"Total experiments: {total_experiments}")
    print(f"  Experiments per fold: {experiments_per_fold} (2 features × 2 spaces × 4 algorithms)")
    print(f"  Number of folds: {len(fold_list)}")
    print(f"{'='*80}\n")

    overall_experiment_count = 0

    # Loop through folds
    for fold_idx in fold_list:
        print(f"\n{'#'*80}")
        print(f"# FOLD {fold_idx}")
        print(f"{'#'*80}\n")

        # Data path for this fold
        data_path = os.path.join(DATA_DIR, f'imputed_train_fold{fold_idx}.csv')
        output_file = os.path.join(OUTPUT_DIR, f'clustering_results_fold{fold_idx}.csv')

        if not os.path.exists(data_path):
            print(f"WARNING: Data file not found: {data_path}")
            continue

        fold_experiment_count = 0

        # Loop through all combinations for this fold
        for feature_type in feature_types:
            for space_type in space_types:
                for algo in algorithms:
                    overall_experiment_count += 1
                    fold_experiment_count += 1
                    experiment_name = f"fold{fold_idx}_{feature_type}_{space_type}_{algo}"

                    print(f"\n[Fold {fold_idx}: {fold_experiment_count}/{experiments_per_fold}] "
                          f"[Overall: {overall_experiment_count}/{total_experiments}]")
                    print(f"Running: {experiment_name}")
                    print("-" * 80)

                    # Setup logging
                    logger, log_path = setup_logging(experiment_name)
                    logging.info(f"Starting Experiment: {experiment_name}")
                    logging.info(f"Log saved to: {log_path}")

                    # Run clustering experiment
                    logging.info(f"Processing data from: {data_path}")
                    metrics, params, best_model_state = run_clustering_experiment(
                        data_path, feature_type, space_type, algo,
                        column_types, FULL_FEATURE_NAMES
                    )

                    if metrics:
                        logging.info(f"Experiment Finished. Score: {metrics['Score']:.4f}, Params: {params}")

                        # Save CSV result
                        save_result_row(
                            output_file,
                            feature_type,
                            space_type,
                            algo,
                            f"Fold{fold_idx}",
                            metrics,
                            params
                        )

                        # Save best AE weights
                        if space_type == 'latent' and best_model_state is not None:
                            ckpt_name = f"{experiment_name}_best.pth"
                            ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)
                            torch.save(best_model_state, ckpt_path)
                            logging.info(f"Saved best AE checkpoint to: {ckpt_path}")

                        logging.info(f"Experiment Completed. Final Score: {metrics['Score']:.4f}")
                        print(f"✓ Completed: Score={metrics['Score']:.4f}, Params={params}")
                    else:
                        logging.error("No valid results (constraints not met).")
                        print(f"✗ Failed: Constraints not satisfied")

        print(f"\n{'='*80}")
        print(f"Fold {fold_idx} completed: {fold_experiment_count} experiments")
        print(f"Results saved to: {output_file}")
        print(f"{'='*80}\n")

    print(f"\n{'#'*80}")
    print(f"# ALL EXPERIMENTS COMPLETED")
    print(f"{'#'*80}")
    print(f"Total experiments run: {overall_experiment_count}")
    print(f"Results directory: {OUTPUT_DIR}")
    print(f"{'#'*80}\n")
