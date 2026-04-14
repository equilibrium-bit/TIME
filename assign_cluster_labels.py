# -*- coding: utf-8 -*-
"""
Assign Cluster Labels to Validation and Test Sets
==================================================
This script assigns cluster labels from training set to validation and test sets
using the nearest centroid method.

For each fold:
1. Load train/val/test data
2. Load best AE model weights
3. Normalize features (fit on train, transform on val/test)
4. Encode to latent space
5. Cluster training set with best hyperparameters
6. Compute centroids
7. Assign val/test labels using nearest centroid
8. Save data with cluster labels

Author: Generated for TIME model project
Date: 2026-01-06
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
import ast
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = '/home/yangxiwen/tmp/TBME/data/imputed_data/mean'
RESULTS_DIR = '/home/yangxiwen/tmp/TBME/results/cluster_analysis'
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, 'checkpoints')
OUTPUT_DIR = '/home/yangxiwen/tmp/TBME/data/processed_data'
N_FOLDS = 5

# Excluded columns
EXCLUDE_COLS = ['hypotension', 'Patient ID', 'St1atistical time']

# Hematology features (23 original + 23 missing = 46)
HEMATOLOGY_FEATURES_ORIGINAL = [
    'White blood cell count', 'Erythrocyte count', 'Hemoglobin', 'Erythrocyte pressure',
    'Mean erythrocyte volume', 'Mean hemoglobin volume', 'Mean hemoglobin concentration',
    'Platelet count', 'Lymphocytes (%)', 'Monocytes (%)', 'Neutrophils (%)',
    'Eosinophils (%)', 'Basophils (%)', 'Lymphocytes', 'Monocytes', 'Neutrophils',
    'Eosinophils', 'Basophils', 'Erythrocyte distribution width', 'Platelet distribution width',
    'Mean platelet volume', 'Ratio of large platelets', 'Platelet compaction'
]
HEMATOLOGY_FEATURES_MISSING = [f"{feat}_missing" for feat in HEMATOLOGY_FEATURES_ORIGINAL]
HEMATOLOGY_FEATURES = HEMATOLOGY_FEATURES_ORIGINAL + HEMATOLOGY_FEATURES_MISSING


# =============================================================================
# Autoencoder Model Definition
# =============================================================================

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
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
    """Get available device"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# Load Best Configuration for Fold
# =============================================================================

def load_best_config_and_latent_dim(fold_idx, checkpoint_path):
    """
    Load best configuration for hematology-latent-Hierarchical from results
    Also infer latent_dim from checkpoint

    Returns:
        dict with keys: n_clusters, linkage, latent_dim
    """
    result_file = os.path.join(RESULTS_DIR, f'clustering_results_fold{fold_idx}.csv')

    if not os.path.exists(result_file):
        raise FileNotFoundError(f"Result file not found: {result_file}")

    # Read CSV (no header)
    df = pd.read_csv(result_file, header=None,
                    names=['Feature_Type', 'Space_Type', 'Algorithm', 'Fold',
                          'SC', 'CH', 'DB', 'DI', 'Score', 'Best_Params'])

    # Filter for hematology-latent-Hierarchical
    mask = ((df['Feature_Type'] == 'hematology') &
            (df['Space_Type'] == 'latent') &
            (df['Algorithm'] == 'Hierarchical'))

    if not mask.any():
        raise ValueError(f"No hematology-latent-Hierarchical result found for fold {fold_idx}")

    # Get the row with highest score for this configuration
    hema_rows = df[mask]
    best_row = hema_rows.loc[hema_rows['Score'].idxmax()]

    # Parse Best_Params to get n_clusters and linkage
    params_str = best_row['Best_Params']
    params_str = params_str.replace(';', ',')
    params = ast.literal_eval(params_str)

    # Infer latent_dim from checkpoint (more reliable than CSV)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"  Inferring latent_dim from checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # encoder.4.weight shape is (latent_dim, 32)
    # So latent_dim = checkpoint['encoder.4.weight'].shape[0]
    latent_dim = checkpoint['encoder.4.weight'].shape[0]

    print(f"  Best config for fold {fold_idx}:")
    print(f"    n_clusters: {params['n_clusters']}")
    print(f"    linkage: {params['linkage']}")
    print(f"    latent_dim: {latent_dim} (inferred from checkpoint)")
    print(f"    CSV reported latent_dim: {params.get('latent_dim', 'N/A')}")
    print(f"    Score: {best_row['Score']:.4f}")

    return {
        'n_clusters': params['n_clusters'],
        'linkage': params['linkage'],
        'latent_dim': latent_dim
    }


# =============================================================================
# Feature Extraction and Normalization
# =============================================================================

def extract_and_normalize_features(train_df, val_df, test_df):
    """
    Extract hematology features and normalize continuous features

    Returns:
        X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    # Extract hematology features
    train_cols = [c for c in HEMATOLOGY_FEATURES if c in train_df.columns]

    if len(train_cols) == 0:
        raise ValueError("No hematology features found in data")

    X_train = train_df[train_cols].values
    X_val = val_df[train_cols].values
    X_test = test_df[train_cols].values

    # Identify continuous (original) vs categorical (missing) indices
    continuous_indices = [i for i, col in enumerate(train_cols)
                         if not col.endswith('_missing')]
    categorical_indices = [i for i, col in enumerate(train_cols)
                          if col.endswith('_missing')]

    print(f"  Extracted {len(train_cols)} features:")
    print(f"    Continuous (original): {len(continuous_indices)}")
    print(f"    Categorical (missing): {len(categorical_indices)}")

    # Normalize only continuous features
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    scaler = StandardScaler()
    X_train_scaled[:, continuous_indices] = scaler.fit_transform(X_train[:, continuous_indices])
    X_val_scaled[:, continuous_indices] = scaler.transform(X_val[:, continuous_indices])
    X_test_scaled[:, continuous_indices] = scaler.transform(X_test[:, continuous_indices])

    print(f"  Normalized {len(continuous_indices)} continuous features")
    print(f"  Kept {len(categorical_indices)} categorical features unchanged")

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# =============================================================================
# Load and Encode with Autoencoder
# =============================================================================

def load_and_encode(X_train, X_val, X_test, fold_idx, latent_dim):
    """
    Load AE model and encode data to latent space

    Returns:
        train_latent, val_latent, test_latent
    """
    # Load model
    checkpoint_path = os.path.join(CHECKPOINT_DIR,
                                   f'fold{fold_idx}_hematology_latent_Hierarchical_best.pth')

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"  Loading AE model from: {checkpoint_path}")

    input_dim = X_train.shape[1]
    device = get_device()

    model = Autoencoder(input_dim, latent_dim).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    print(f"  Model loaded: {input_dim} → {latent_dim} dimensions")

    # Encode to latent space
    with torch.no_grad():
        _, train_latent = model(torch.FloatTensor(X_train).to(device))
        _, val_latent = model(torch.FloatTensor(X_val).to(device))
        _, test_latent = model(torch.FloatTensor(X_test).to(device))

    train_latent = train_latent.cpu().numpy()
    val_latent = val_latent.cpu().numpy()
    test_latent = test_latent.cpu().numpy()

    print(f"  Encoded to latent space:")
    print(f"    Train: {train_latent.shape}")
    print(f"    Val:   {val_latent.shape}")
    print(f"    Test:  {test_latent.shape}")

    return train_latent, val_latent, test_latent


# =============================================================================
# Clustering and Centroid Assignment
# =============================================================================

def cluster_and_assign(train_latent, val_latent, test_latent, n_clusters, linkage):
    """
    Cluster training set and assign val/test using nearest centroid

    Returns:
        train_labels, val_labels, test_labels, centroids
    """
    print(f"  Clustering training set (n_clusters={n_clusters}, linkage={linkage})...")

    # Cluster training set
    clusterer = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    train_labels = clusterer.fit_predict(train_latent)

    print(f"  Training set cluster distribution:")
    unique, counts = np.unique(train_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"    Cluster {cluster_id}: {count} samples ({count/len(train_labels)*100:.1f}%)")

    # Compute centroids
    centroids = np.array([train_latent[train_labels == k].mean(axis=0)
                         for k in range(n_clusters)])
    print(f"  Computed {n_clusters} centroids")

    # Assign val and test using nearest centroid
    print(f"  Assigning validation set using nearest centroid...")
    distances_val = pairwise_distances(val_latent, centroids, metric='euclidean')
    val_labels = np.argmin(distances_val, axis=1)

    print(f"  Validation set cluster distribution:")
    unique, counts = np.unique(val_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"    Cluster {cluster_id}: {count} samples ({count/len(val_labels)*100:.1f}%)")

    print(f"  Assigning test set using nearest centroid...")
    distances_test = pairwise_distances(test_latent, centroids, metric='euclidean')
    test_labels = np.argmin(distances_test, axis=1)

    print(f"  Test set cluster distribution:")
    unique, counts = np.unique(test_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"    Cluster {cluster_id}: {count} samples ({count/len(test_labels)*100:.1f}%)")

    return train_labels, val_labels, test_labels, centroids


# =============================================================================
# Save Results
# =============================================================================

def save_with_labels(train_df, val_df, test_df, train_labels, val_labels, test_labels, fold_idx):
    """
    Add cluster labels to dataframes and save
    """
    # Add cluster label column
    train_df_out = train_df.copy()
    val_df_out = val_df.copy()
    test_df_out = test_df.copy()

    train_df_out['cluster_label'] = train_labels
    val_df_out['cluster_label'] = val_labels
    test_df_out['cluster_label'] = test_labels

    # Create output directory
    fold_output_dir = os.path.join(OUTPUT_DIR, f'fold{fold_idx}')
    os.makedirs(fold_output_dir, exist_ok=True)

    # Save files
    train_path = os.path.join(fold_output_dir, 'train_with_clusters.csv')
    val_path = os.path.join(fold_output_dir, 'val_with_clusters.csv')
    test_path = os.path.join(fold_output_dir, 'test_with_clusters.csv')

    train_df_out.to_csv(train_path, index=False)
    val_df_out.to_csv(val_path, index=False)
    test_df_out.to_csv(test_path, index=False)

    print(f"  Saved results to: {fold_output_dir}")
    print(f"    train_with_clusters.csv: {len(train_df_out)} rows")
    print(f"    val_with_clusters.csv:   {len(val_df_out)} rows")
    print(f"    test_with_clusters.csv:  {len(test_df_out)} rows")


# =============================================================================
# Main Processing Loop
# =============================================================================

def process_fold(fold_idx):
    """Process a single fold"""
    print(f"\n{'='*80}")
    print(f"Processing Fold {fold_idx}")
    print(f"{'='*80}")

    # 1. Load data
    print(f"\nStep 1: Loading data...")
    train_path = os.path.join(DATA_DIR, f'imputed_train_fold{fold_idx}.csv')
    val_path = os.path.join(DATA_DIR, f'imputed_val_fold{fold_idx}.csv')
    test_path = os.path.join(DATA_DIR, f'imputed_test_fold{fold_idx}.csv')

    if not all([os.path.exists(p) for p in [train_path, val_path, test_path]]):
        raise FileNotFoundError(f"Data files not found for fold {fold_idx}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    print(f"  Loaded:")
    print(f"    Train: {train_df.shape}")
    print(f"    Val:   {val_df.shape}")
    print(f"    Test:  {test_df.shape}")

    # 2. Get checkpoint path first (needed to infer latent_dim)
    checkpoint_path = os.path.join(CHECKPOINT_DIR,
                                   f'fold{fold_idx}_hematology_latent_Hierarchical_best.pth')

    # 3. Load best configuration (including latent_dim from checkpoint)
    print(f"\nStep 2: Loading best configuration...")
    config = load_best_config_and_latent_dim(fold_idx, checkpoint_path)

    # 4. Extract and normalize features
    print(f"\nStep 3: Extracting and normalizing features...")
    X_train, X_val, X_test, scaler = extract_and_normalize_features(train_df, val_df, test_df)

    # 5. Load AE and encode to latent space
    print(f"\nStep 4: Encoding to latent space...")
    train_latent, val_latent, test_latent = load_and_encode(
        X_train, X_val, X_test, fold_idx, config['latent_dim']
    )

    # 5. Cluster and assign labels
    print(f"\nStep 5: Clustering and assigning labels...")
    train_labels, val_labels, test_labels, centroids = cluster_and_assign(
        train_latent, val_latent, test_latent,
        config['n_clusters'], config['linkage']
    )

    # 6. Save results
    print(f"\nStep 6: Saving results...")
    save_with_labels(train_df, val_df, test_df,
                    train_labels, val_labels, test_labels,
                    fold_idx)

    print(f"\nFold {fold_idx} completed successfully!")

    return {
        'fold': fold_idx,
        'n_clusters': config['n_clusters'],
        'latent_dim': config['latent_dim'],
        'train_size': len(train_df),
        'val_size': len(val_df),
        'test_size': len(test_df)
    }


def main():
    """Main function"""
    print("="*80)
    print("Assign Cluster Labels to Validation and Test Sets")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Results directory: {RESULTS_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Number of folds: {N_FOLDS}")

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Process each fold
    results = []
    for fold_idx in range(N_FOLDS):
        try:
            result = process_fold(fold_idx)
            results.append(result)
        except Exception as e:
            print(f"\nERROR processing fold {fold_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Summary
    print(f"\n{'='*80}")
    print("Summary")
    print(f"{'='*80}")
    print(f"\nSuccessfully processed {len(results)}/{N_FOLDS} folds:")
    for result in results:
        print(f"  Fold {result['fold']}: "
              f"{result['n_clusters']} clusters, "
              f"latent_dim={result['latent_dim']}, "
              f"train={result['train_size']}, "
              f"val={result['val_size']}, "
              f"test={result['test_size']}")

    print(f"\nAll results saved to: {OUTPUT_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()
