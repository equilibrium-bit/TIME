# -*- coding: utf-8 -*-
"""
Prevalence Analysis for TIME Model
===================================
This script performs comprehensive prevalence analysis on clustering results:
1. Within-Patient Consistency Analysis
2. Patient-Level Prevalence Analysis (100% consistent patients)
3. Session-Level Prevalence Analysis (GEE with all sessions)
4. Cross-Fold Meta-Analysis

Author: Generated for TIME model project
Date: 2026-01-27
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, norm
import os
import warnings
import sys

warnings.filterwarnings("ignore")

# Set matplotlib backend
import matplotlib
matplotlib.use('Agg')

# Set publication-quality style
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})

# =============================================================================
# Configuration
# =============================================================================

# Data paths
DATA_DIR = r'/home/yangxiwen/tmp/TBME/data/processed_data'
OUTPUT_DIR = r'/home/yangxiwen/tmp/TBME/results/prevalence_analysis'

# Create output subdirectories
CONSISTENCY_DIR = os.path.join(OUTPUT_DIR, 'consistency')
PATIENT_DIR = os.path.join(OUTPUT_DIR, 'patient_level')
SESSION_DIR = os.path.join(OUTPUT_DIR, 'session_level')
META_DIR = os.path.join(OUTPUT_DIR, 'meta_analysis')

for dir_path in [CONSISTENCY_DIR, PATIENT_DIR, SESSION_DIR, META_DIR]:
    os.makedirs(dir_path, exist_ok=True)

N_FOLDS = 5
IDH_THRESHOLD = 0.30  # >=30% sessions with IDH defines an IDH patient

# =============================================================================
# Analysis 1: Within-Patient Consistency Analysis
# =============================================================================

def analyze_within_patient_consistency(df, fold_idx):
    """
    Analyze within-patient clustering consistency

    Args:
        df: DataFrame with columns ['Patient ID', 'cluster_label', 'hypotension']
        fold_idx: Fold index

    Returns:
        DataFrame with consistency statistics per patient
    """
    print(f"\n{'='*80}")
    print(f"Analysis 1: Within-Patient Consistency - Fold {fold_idx}")
    print(f"{'='*80}")

    patient_stats = []

    for patient_id in df['Patient ID'].unique():
        patient_data = df[df['Patient ID'] == patient_id]
        n_sessions = len(patient_data)

        # Cluster distribution
        cluster_counts = patient_data['cluster_label'].value_counts()
        n_cluster0 = cluster_counts.get(0, 0)
        n_cluster1 = cluster_counts.get(1, 0)

        # Consistency score (proportion in dominant cluster)
        consistency = cluster_counts.max() / n_sessions
        dominant_cluster = cluster_counts.idxmax()

        # Cross-cluster indicator
        is_cross_cluster = (n_cluster0 > 0) and (n_cluster1 > 0)

        patient_stats.append({
            'Fold': fold_idx,
            'Patient_ID': patient_id,
            'N_Sessions': n_sessions,
            'N_Cluster0': n_cluster0,
            'N_Cluster1': n_cluster1,
            'Consistency': consistency,
            'Dominant_Cluster': dominant_cluster,
            'Is_Cross_Cluster': is_cross_cluster,
            'Is_100_Consistent': (consistency == 1.0)
        })

    stats_df = pd.DataFrame(patient_stats)

    # Summary statistics
    n_patients = len(stats_df)
    mean_consistency = stats_df['Consistency'].mean()
    median_consistency = stats_df['Consistency'].median()
    n_100_consistent = stats_df['Is_100_Consistent'].sum()
    n_cross_cluster = stats_df['Is_Cross_Cluster'].sum()

    print(f"\nTotal patients: {n_patients}")
    print(f"Total sessions: {len(df)}")
    print(f"Mean sessions per patient: {stats_df['N_Sessions'].mean():.2f}")
    print(f"\nConsistency Statistics:")
    print(f"  Mean consistency: {mean_consistency:.4f} ({mean_consistency*100:.1f}%)")
    print(f"  Median consistency: {median_consistency:.4f} ({median_consistency*100:.1f}%)")
    print(f"  100% consistent patients: {n_100_consistent} ({n_100_consistent/n_patients*100:.1f}%)")
    print(f"  Cross-cluster patients: {n_cross_cluster} ({n_cross_cluster/n_patients*100:.1f}%)")

    # Save results
    save_path = os.path.join(CONSISTENCY_DIR, f'consistency_fold{fold_idx}.csv')
    stats_df.to_csv(save_path, index=False)
    print(f"\n[OK] Saved consistency analysis to: {save_path}")

    # Visualization
    plot_consistency_distribution(stats_df, fold_idx)

    return stats_df


def plot_consistency_distribution(stats_df, fold_idx):
    """Plot consistency score distribution"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Histogram of consistency scores
    ax1.hist(stats_df['Consistency'], bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(stats_df['Consistency'].mean(), color='red', linestyle='--',
                linewidth=2, label=f"Mean: {stats_df['Consistency'].mean():.3f}")
    ax1.axvline(stats_df['Consistency'].median(), color='orange', linestyle='--',
                linewidth=2, label=f"Median: {stats_df['Consistency'].median():.3f}")
    ax1.set_xlabel('Consistency Score', fontweight='bold')
    ax1.set_ylabel('Number of Patients', fontweight='bold')
    ax1.set_title(f'Within-Patient Consistency Distribution - Fold {fold_idx}', fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3, linestyle='--')

    # Scatter: sessions vs consistency
    ax2.scatter(stats_df['N_Sessions'], stats_df['Consistency'], alpha=0.5, s=30, color='steelblue')
    ax2.set_xlabel('Number of Sessions per Patient', fontweight='bold')
    ax2.set_ylabel('Consistency Score', fontweight='bold')
    ax2.set_title(f'Consistency vs. Number of Sessions - Fold {fold_idx}', fontweight='bold')
    ax2.grid(alpha=0.3, linestyle='--')

    plt.tight_layout()
    save_path = os.path.join(CONSISTENCY_DIR, f'consistency_fold{fold_idx}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Saved consistency visualization to: {save_path}")


# =============================================================================
# Analysis 2: Patient-Level Prevalence Analysis (100% Consistent Patients)
# =============================================================================

def analyze_patient_level_prevalence(df, consistency_df, fold_idx):
    """
    Analyze IDH prevalence at patient level for 100% consistent patients

    Args:
        df: DataFrame with all sessions
        consistency_df: DataFrame from consistency analysis
        fold_idx: Fold index

    Returns:
        DataFrame with patient-level prevalence results
    """
    print(f"\n{'='*80}")
    print(f"Analysis 2: Patient-Level Prevalence (100% Consistent) - Fold {fold_idx}")
    print(f"{'='*80}")

    # Filter 100% consistent patients
    consistent_patients = consistency_df[consistency_df['Is_100_Consistent'] == True]
    n_consistent = len(consistent_patients)

    print(f"\n100% consistent patients: {n_consistent} ({n_consistent/len(consistency_df)*100:.1f}%)")

    if n_consistent < 10:
        print("WARNING: Too few 100% consistent patients for reliable analysis")
        return None

    # Calculate patient-level IDH rate
    patient_idh_stats = []

    for _, patient_row in consistent_patients.iterrows():
        patient_id = patient_row['Patient_ID']
        patient_cluster = patient_row['Dominant_Cluster']

        patient_sessions = df[df['Patient ID'] == patient_id]
        n_sessions = len(patient_sessions)
        n_idh_sessions = patient_sessions['hypotension'].sum()
        idh_rate = n_idh_sessions / n_sessions

        # Define IDH patient (>=30% sessions with IDH)
        is_idh_patient = (idh_rate >= IDH_THRESHOLD)

        patient_idh_stats.append({
            'Patient_ID': patient_id,
            'Cluster': patient_cluster,
            'N_Sessions': n_sessions,
            'N_IDH_Sessions': n_idh_sessions,
            'IDH_Rate': idh_rate,
            'Is_IDH_Patient': is_idh_patient
        })

    patient_df = pd.DataFrame(patient_idh_stats)

    # Construct contingency table
    contingency = pd.crosstab(patient_df['Is_IDH_Patient'], patient_df['Cluster'])

    print(f"\nContingency Table:")
    print(contingency)

    # Extract counts
    if contingency.shape == (2, 2):
        # Standard 2x2 table
        idh_c0 = contingency.loc[True, 0] if True in contingency.index and 0 in contingency.columns else 0
        idh_c1 = contingency.loc[True, 1] if True in contingency.index and 1 in contingency.columns else 0
        non_idh_c0 = contingency.loc[False, 0] if False in contingency.index and 0 in contingency.columns else 0
        non_idh_c1 = contingency.loc[False, 1] if False in contingency.index and 1 in contingency.columns else 0
    else:
        print("WARNING: Contingency table is not 2x2, skipping statistical test")
        return None

    table = np.array([[idh_c0, idh_c1], [non_idh_c0, non_idh_c1]])

    # Calculate prevalence
    n_c0 = idh_c0 + non_idh_c0
    n_c1 = idh_c1 + non_idh_c1
    prev_c0 = idh_c0 / n_c0 if n_c0 > 0 else 0
    prev_c1 = idh_c1 / n_c1 if n_c1 > 0 else 0

    print(f"\nPrevalence:")
    print(f"  Cluster 0: {idh_c0}/{n_c0} ({prev_c0:.2%})")
    print(f"  Cluster 1: {idh_c1}/{n_c1} ({prev_c1:.2%})")

    # Statistical test
    if np.min(table) >= 5:
        # Chi-square test
        chi2, p_value, dof, expected = chi2_contingency(table)
        test_used = "Chi-square"
        print(f"\nChi-square test:")
        print(f"  Chi2 = {chi2:.4f}")
        print(f"  p-value = {p_value:.4e}")
    else:
        # Fisher's exact test
        odds_ratio, p_value = fisher_exact(table)
        chi2 = np.nan
        test_used = "Fisher's exact"
        print(f"\nFisher's exact test:")
        print(f"  Odds ratio = {odds_ratio:.4f}")
        print(f"  p-value = {p_value:.4e}")

    # Effect sizes
    # Relative Risk
    rr = prev_c0 / prev_c1 if prev_c1 > 0 else np.nan

    # Odds Ratio
    or_value = (idh_c0 * non_idh_c1) / (idh_c1 * non_idh_c0) if (idh_c1 * non_idh_c0) > 0 else np.nan

    # Cramér's V
    n_total = table.sum()
    cramers_v = np.sqrt(chi2 / n_total) if not np.isnan(chi2) else np.nan

    # Risk Difference
    risk_diff = prev_c0 - prev_c1

    print(f"\nEffect Sizes:")
    print(f"  Relative Risk (RR): {rr:.4f}")
    print(f"  Odds Ratio (OR): {or_value:.4f}")
    print(f"  Cramér's V: {cramers_v:.4f}")
    print(f"  Risk Difference: {risk_diff:.4f} ({risk_diff*100:.2f}%)")

    # Save results
    results = {
        'Fold': fold_idx,
        'N_Patients_Total': n_consistent,
        'N_Patients_Cluster0': n_c0,
        'N_Patients_Cluster1': n_c1,
        'N_IDH_Patients_Cluster0': idh_c0,
        'N_IDH_Patients_Cluster1': idh_c1,
        'Prevalence_Cluster0': prev_c0,
        'Prevalence_Cluster1': prev_c1,
        'Test_Used': test_used,
        'Chi2': chi2,
        'P_value': p_value,
        'RR': rr,
        'OR': or_value,
        'Cramers_V': cramers_v,
        'Risk_Difference': risk_diff
    }

    results_df = pd.DataFrame([results])
    save_path = os.path.join(PATIENT_DIR, f'patient_prevalence_fold{fold_idx}.csv')
    results_df.to_csv(save_path, index=False)
    print(f"\n[OK] Saved patient-level prevalence to: {save_path}")

    # Visualization
    plot_patient_prevalence(results, fold_idx)

    return results_df


def plot_patient_prevalence(results, fold_idx):
    """Plot patient-level prevalence"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Bar plot of prevalence
    clusters = [0, 1]
    prevalences = [results['Prevalence_Cluster0'], results['Prevalence_Cluster1']]
    colors = ['#1f77b4', '#ff7f0e']

    bars = ax1.bar(clusters, prevalences, color=colors, alpha=0.7, edgecolor='black', width=0.6)
    ax1.set_xlabel('Cluster', fontweight='bold')
    ax1.set_ylabel('IDH Patient Prevalence', fontweight='bold')
    ax1.set_title(f'Patient-Level IDH Prevalence - Fold {fold_idx}\n(100% Consistent Patients)',
                  fontweight='bold')
    ax1.set_ylim([0, 1])
    ax1.set_xticks(clusters)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on bars
    for bar, prev in zip(bars, prevalences):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{prev:.1%}', ha='center', va='bottom', fontweight='bold')

    # Add p-value annotation
    p_val = results['P_value']
    sig_text = f"p = {p_val:.4f}" if p_val >= 0.001 else f"p < 0.001"
    ax1.text(0.5, 0.95, f"{results['Test_Used']}\n{sig_text}",
            transform=ax1.transAxes, ha='center', va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Stacked bar plot of counts
    n_idh = [results['N_IDH_Patients_Cluster0'], results['N_IDH_Patients_Cluster1']]
    n_non_idh = [results['N_Patients_Cluster0'] - results['N_IDH_Patients_Cluster0'],
                 results['N_Patients_Cluster1'] - results['N_IDH_Patients_Cluster1']]

    ax2.bar(clusters, n_idh, label='IDH Patients', color='#d62728', alpha=0.7, width=0.6)
    ax2.bar(clusters, n_non_idh, bottom=n_idh, label='Non-IDH Patients',
            color='#2ca02c', alpha=0.7, width=0.6)
    ax2.set_xlabel('Cluster', fontweight='bold')
    ax2.set_ylabel('Number of Patients', fontweight='bold')
    ax2.set_title(f'Patient Distribution - Fold {fold_idx}', fontweight='bold')
    ax2.set_xticks(clusters)
    ax2.legend(loc='best')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    save_path = os.path.join(PATIENT_DIR, f'patient_prevalence_fold{fold_idx}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Saved patient-level visualization to: {save_path}")


# =============================================================================
# Analysis 3: Session-Level Prevalence Analysis (GEE)
# =============================================================================

def analyze_session_level_prevalence(df, fold_idx):
    """
    Analyze IDH prevalence at session level using GEE

    Args:
        df: DataFrame with all sessions
        fold_idx: Fold index

    Returns:
        DataFrame with session-level prevalence results
    """
    print(f"\n{'='*80}")
    print(f"Analysis 3: Session-Level Prevalence (GEE) - Fold {fold_idx}")
    print(f"{'='*80}")

    # Calculate session-level prevalence
    session_stats = df.groupby('cluster_label').agg({
        'hypotension': ['count', 'sum', 'mean']
    }).reset_index()

    session_stats.columns = ['Cluster', 'N_Sessions', 'N_IDH_Sessions', 'Prevalence']

    print(f"\nSession-Level Prevalence:")
    for _, row in session_stats.iterrows():
        print(f"  Cluster {int(row['Cluster'])}: {int(row['N_IDH_Sessions'])}/{int(row['N_Sessions'])} "
              f"({row['Prevalence']:.2%})")

    # Try GEE analysis
    try:
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.families import Binomial
        from statsmodels.genmod.cov_struct import Exchangeable

        print(f"\nPerforming GEE analysis...")

        # Prepare data for GEE
        gee_data = df[['hypotension', 'cluster_label', 'Patient ID']].copy()
        gee_data['cluster_label'] = gee_data['cluster_label'].astype('category')

        # Fit GEE model
        model = GEE.from_formula(
            "hypotension ~ C(cluster_label)",
            groups="Patient ID",
            data=gee_data,
            family=Binomial(),
            cov_struct=Exchangeable()
        )

        result = model.fit()

        print(f"\nGEE Results:")
        print(result.summary())

        # Extract coefficients
        # C(cluster_label)[T.1] represents Cluster 1 vs Cluster 0
        if 'C(cluster_label)[T.1]' in result.params.index:
            coef = result.params['C(cluster_label)[T.1]']
            se = result.bse['C(cluster_label)[T.1]']
            p_value = result.pvalues['C(cluster_label)[T.1]']

            # Calculate OR and 95% CI
            or_value = np.exp(coef)
            or_ci_lower = np.exp(coef - 1.96 * se)
            or_ci_upper = np.exp(coef + 1.96 * se)

            print(f"\nGEE Odds Ratio (Cluster 1 vs Cluster 0):")
            print(f"  OR = {or_value:.4f}")
            print(f"  95% CI: [{or_ci_lower:.4f}, {or_ci_upper:.4f}]")
            print(f"  p-value = {p_value:.4e}")

            gee_success = True
        else:
            print("WARNING: Could not extract GEE coefficient")
            gee_success = False
            or_value = np.nan
            or_ci_lower = np.nan
            or_ci_upper = np.nan
            p_value = np.nan

    except Exception as e:
        print(f"\nWARNING: GEE analysis failed: {e}")
        print("Falling back to naive chi-square test")
        gee_success = False
        or_value = np.nan
        or_ci_lower = np.nan
        or_ci_upper = np.nan
        p_value = np.nan

    # Naive chi-square test (for comparison)
    contingency = pd.crosstab(df['cluster_label'], df['hypotension'])
    chi2, p_naive, dof, expected = chi2_contingency(contingency)

    print(f"\nNaive Chi-square test (ignoring within-patient correlation):")
    print(f"  Chi2 = {chi2:.4f}")
    print(f"  p-value = {p_naive:.4e}")
    print(f"  NOTE: This p-value may be overly optimistic!")

    # Effect sizes
    prev_c0 = session_stats[session_stats['Cluster'] == 0]['Prevalence'].values[0]
    prev_c1 = session_stats[session_stats['Cluster'] == 1]['Prevalence'].values[0]

    # Relative Risk
    rr = prev_c0 / prev_c1 if prev_c1 > 0 else np.nan

    # Cohen's h
    cohens_h = 2 * (np.arcsin(np.sqrt(prev_c0)) - np.arcsin(np.sqrt(prev_c1)))

    # Cramér's V
    n_total = len(df)
    cramers_v = np.sqrt(chi2 / n_total)

    print(f"\nEffect Sizes:")
    print(f"  Relative Risk (RR): {rr:.4f}")
    print(f"  Cohen's h: {cohens_h:.4f}")
    print(f"  Cramér's V: {cramers_v:.4f}")

    # Save results
    results = {
        'Fold': fold_idx,
        'N_Sessions_Total': len(df),
        'N_Sessions_Cluster0': int(session_stats[session_stats['Cluster'] == 0]['N_Sessions'].values[0]),
        'N_Sessions_Cluster1': int(session_stats[session_stats['Cluster'] == 1]['N_Sessions'].values[0]),
        'N_IDH_Cluster0': int(session_stats[session_stats['Cluster'] == 0]['N_IDH_Sessions'].values[0]),
        'N_IDH_Cluster1': int(session_stats[session_stats['Cluster'] == 1]['N_IDH_Sessions'].values[0]),
        'Prevalence_Cluster0': prev_c0,
        'Prevalence_Cluster1': prev_c1,
        'GEE_Success': gee_success,
        'GEE_OR': or_value,
        'GEE_OR_CI_Lower': or_ci_lower,
        'GEE_OR_CI_Upper': or_ci_upper,
        'GEE_P_value': p_value,
        'Naive_Chi2': chi2,
        'Naive_P_value': p_naive,
        'RR': rr,
        'Cohens_h': cohens_h,
        'Cramers_V': cramers_v
    }

    results_df = pd.DataFrame([results])
    save_path = os.path.join(SESSION_DIR, f'session_prevalence_fold{fold_idx}.csv')
    results_df.to_csv(save_path, index=False)
    print(f"\n[OK] Saved session-level prevalence to: {save_path}")

    # Visualization
    plot_session_prevalence(results, fold_idx)

    return results_df


def plot_session_prevalence(results, fold_idx):
    """Plot session-level prevalence"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Bar plot of prevalence
    clusters = [0, 1]
    prevalences = [results['Prevalence_Cluster0'], results['Prevalence_Cluster1']]
    colors = ['#1f77b4', '#ff7f0e']

    bars = ax1.bar(clusters, prevalences, color=colors, alpha=0.7, edgecolor='black', width=0.6)
    ax1.set_xlabel('Cluster', fontweight='bold')
    ax1.set_ylabel('IDH Session Prevalence', fontweight='bold')
    ax1.set_title(f'Session-Level IDH Prevalence - Fold {fold_idx}\n(All Sessions)',
                  fontweight='bold')
    ax1.set_ylim([0, 1])
    ax1.set_xticks(clusters)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on bars
    for bar, prev in zip(bars, prevalences):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{prev:.1%}', ha='center', va='bottom', fontweight='bold')

    # Add GEE results annotation
    if results['GEE_Success']:
        or_val = results['GEE_OR']
        p_val = results['GEE_P_value']
        sig_text = f"p = {p_val:.4f}" if p_val >= 0.001 else f"p < 0.001"
        ax1.text(0.5, 0.95, f"GEE OR = {or_val:.3f}\n{sig_text}",
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    else:
        ax1.text(0.5, 0.95, "GEE analysis failed",
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

    # Stacked bar plot of counts
    n_idh = [results['N_IDH_Cluster0'], results['N_IDH_Cluster1']]
    n_non_idh = [results['N_Sessions_Cluster0'] - results['N_IDH_Cluster0'],
                 results['N_Sessions_Cluster1'] - results['N_IDH_Cluster1']]

    ax2.bar(clusters, n_idh, label='IDH Sessions', color='#d62728', alpha=0.7, width=0.6)
    ax2.bar(clusters, n_non_idh, bottom=n_idh, label='Non-IDH Sessions',
            color='#2ca02c', alpha=0.7, width=0.6)
    ax2.set_xlabel('Cluster', fontweight='bold')
    ax2.set_ylabel('Number of Sessions', fontweight='bold')
    ax2.set_title(f'Session Distribution - Fold {fold_idx}', fontweight='bold')
    ax2.set_xticks(clusters)
    ax2.legend(loc='best')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    save_path = os.path.join(SESSION_DIR, f'session_prevalence_fold{fold_idx}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Saved session-level visualization to: {save_path}")


# =============================================================================
# Analysis 4: Cross-Fold Meta-Analysis
# =============================================================================

def meta_analyze_patient_level(patient_results_list):
    """
    Meta-analyze patient-level results across folds

    Args:
        patient_results_list: List of DataFrames from each fold

    Returns:
        DataFrame with meta-analysis results
    """
    print(f"\n{'='*80}")
    print(f"Meta-Analysis: Patient-Level Results")
    print(f"{'='*80}")

    # Combine all folds
    all_results = pd.concat(patient_results_list, ignore_index=True)

    # Summary statistics
    print(f"\nPatient-Level Results Across {len(patient_results_list)} Folds:")
    print(f"\nPrevalence (Cluster 0):")
    print(f"  Mean: {all_results['Prevalence_Cluster0'].mean():.2%}")
    print(f"  Std: {all_results['Prevalence_Cluster0'].std():.2%}")
    print(f"  Range: [{all_results['Prevalence_Cluster0'].min():.2%}, {all_results['Prevalence_Cluster0'].max():.2%}]")

    print(f"\nPrevalence (Cluster 1):")
    print(f"  Mean: {all_results['Prevalence_Cluster1'].mean():.2%}")
    print(f"  Std: {all_results['Prevalence_Cluster1'].std():.2%}")
    print(f"  Range: [{all_results['Prevalence_Cluster1'].min():.2%}, {all_results['Prevalence_Cluster1'].max():.2%}]")

    # Count significant folds
    n_significant = (all_results['P_value'] < 0.05).sum()
    print(f"\nSignificant folds (p < 0.05): {n_significant}/{len(patient_results_list)}")

    # Save summary
    summary = {
        'Analysis': 'Patient-Level',
        'N_Folds': len(patient_results_list),
        'Mean_Prevalence_Cluster0': all_results['Prevalence_Cluster0'].mean(),
        'Std_Prevalence_Cluster0': all_results['Prevalence_Cluster0'].std(),
        'Mean_Prevalence_Cluster1': all_results['Prevalence_Cluster1'].mean(),
        'Std_Prevalence_Cluster1': all_results['Prevalence_Cluster1'].std(),
        'Mean_RR': all_results['RR'].mean(),
        'Std_RR': all_results['RR'].std(),
        'Mean_OR': all_results['OR'].mean(),
        'Std_OR': all_results['OR'].std(),
        'N_Significant_Folds': n_significant
    }

    summary_df = pd.DataFrame([summary])
    save_path = os.path.join(META_DIR, 'patient_level_meta_analysis.csv')
    summary_df.to_csv(save_path, index=False)

    # Save detailed results
    all_results.to_csv(os.path.join(META_DIR, 'patient_level_all_folds.csv'), index=False)

    print(f"\n[OK] Saved patient-level meta-analysis to: {save_path}")

    return summary_df


def meta_analyze_session_level(session_results_list):
    """
    Meta-analyze session-level results across folds using inverse-variance weighting

    Args:
        session_results_list: List of DataFrames from each fold

    Returns:
        DataFrame with meta-analysis results
    """
    print(f"\n{'='*80}")
    print(f"Meta-Analysis: Session-Level Results (Inverse-Variance Weighting)")
    print(f"{'='*80}")

    # Combine all folds
    all_results = pd.concat(session_results_list, ignore_index=True)

    # Filter successful GEE results
    gee_results = all_results[all_results['GEE_Success'] == True].copy()

    if len(gee_results) == 0:
        print("WARNING: No successful GEE results to meta-analyze")
        return None

    print(f"\nSuccessful GEE analyses: {len(gee_results)}/{len(session_results_list)} folds")

    # Calculate log(OR) and SE
    gee_results['log_OR'] = np.log(gee_results['GEE_OR'])
    gee_results['SE'] = (np.log(gee_results['GEE_OR_CI_Upper']) - np.log(gee_results['GEE_OR_CI_Lower'])) / (2 * 1.96)

    # Inverse-variance weights
    gee_results['weight'] = 1 / (gee_results['SE'] ** 2)

    # Pooled log(OR)
    pooled_log_or = (gee_results['log_OR'] * gee_results['weight']).sum() / gee_results['weight'].sum()
    pooled_se = np.sqrt(1 / gee_results['weight'].sum())

    # Pooled OR and 95% CI
    pooled_or = np.exp(pooled_log_or)
    pooled_ci_lower = np.exp(pooled_log_or - 1.96 * pooled_se)
    pooled_ci_upper = np.exp(pooled_log_or + 1.96 * pooled_se)

    # Pooled p-value
    z_score = pooled_log_or / pooled_se
    pooled_p = 2 * (1 - norm.cdf(abs(z_score)))

    print(f"\nPooled GEE Results (Inverse-Variance Weighted):")
    print(f"  Pooled OR: {pooled_or:.4f}")
    print(f"  95% CI: [{pooled_ci_lower:.4f}, {pooled_ci_upper:.4f}]")
    print(f"  p-value: {pooled_p:.4e}")

    # Heterogeneity (I2 statistic)
    Q = ((gee_results['log_OR'] - pooled_log_or) ** 2 * gee_results['weight']).sum()
    df = len(gee_results) - 1
    I2 = max(0, (Q - df) / Q) * 100 if Q > 0 else 0

    print(f"\nHeterogeneity:")
    print(f"  Q statistic: {Q:.4f}")
    print(f"  I2 statistic: {I2:.1f}%")

    if I2 < 25:
        print("  Interpretation: Low heterogeneity")
    elif I2 < 50:
        print("  Interpretation: Moderate heterogeneity")
    else:
        print("  Interpretation: High heterogeneity")

    # Summary statistics (descriptive)
    print(f"\nSession-Level Prevalence Across Folds:")
    print(f"  Cluster 0: {all_results['Prevalence_Cluster0'].mean():.2%} ± {all_results['Prevalence_Cluster0'].std():.2%}")
    print(f"  Cluster 1: {all_results['Prevalence_Cluster1'].mean():.2%} ± {all_results['Prevalence_Cluster1'].std():.2%}")

    # Count significant folds
    n_significant = (gee_results['GEE_P_value'] < 0.05).sum()
    print(f"\nSignificant folds (p < 0.05): {n_significant}/{len(gee_results)}")

    # Save results
    meta_results = {
        'Analysis': 'Session-Level (GEE)',
        'N_Folds': len(session_results_list),
        'N_Successful_GEE': len(gee_results),
        'Pooled_OR': pooled_or,
        'Pooled_OR_CI_Lower': pooled_ci_lower,
        'Pooled_OR_CI_Upper': pooled_ci_upper,
        'Pooled_P_value': pooled_p,
        'Q_statistic': Q,
        'I2_statistic': I2,
        'Mean_Prevalence_Cluster0': all_results['Prevalence_Cluster0'].mean(),
        'Std_Prevalence_Cluster0': all_results['Prevalence_Cluster0'].std(),
        'Mean_Prevalence_Cluster1': all_results['Prevalence_Cluster1'].mean(),
        'Std_Prevalence_Cluster1': all_results['Prevalence_Cluster1'].std(),
        'Mean_RR': all_results['RR'].mean(),
        'Std_RR': all_results['RR'].std(),
        'Mean_Cohens_h': all_results['Cohens_h'].mean(),
        'N_Significant_Folds': n_significant
    }

    meta_df = pd.DataFrame([meta_results])
    save_path = os.path.join(META_DIR, 'session_level_meta_analysis.csv')
    meta_df.to_csv(save_path, index=False)

    # Save detailed results
    all_results.to_csv(os.path.join(META_DIR, 'session_level_all_folds.csv'), index=False)

    print(f"\n[OK] Saved session-level meta-analysis to: {save_path}")

    # Create forest plot
    plot_forest_plot(gee_results, pooled_or, pooled_ci_lower, pooled_ci_upper)

    return meta_df


def plot_forest_plot(gee_results, pooled_or, pooled_ci_lower, pooled_ci_upper):
    """Create forest plot for meta-analysis"""
    fig, ax = plt.subplots(figsize=(10, 6))

    n_folds = len(gee_results)
    y_positions = np.arange(n_folds + 1)

    # Plot individual fold results
    for i, (_, row) in enumerate(gee_results.iterrows()):
        fold = int(row['Fold'])
        or_val = row['GEE_OR']
        ci_lower = row['GEE_OR_CI_Lower']
        ci_upper = row['GEE_OR_CI_Upper']

        # Plot point and CI
        ax.plot(or_val, i, 'o', markersize=8, color='steelblue')
        ax.plot([ci_lower, ci_upper], [i, i], '-', linewidth=2, color='steelblue')

        # Add fold label
        ax.text(-0.1, i, f'Fold {fold}', ha='right', va='center', fontsize=10)

    # Plot pooled result
    ax.plot(pooled_or, n_folds, 'D', markersize=10, color='darkred', label='Pooled')
    ax.plot([pooled_ci_lower, pooled_ci_upper], [n_folds, n_folds], '-',
            linewidth=3, color='darkred')
    ax.text(-0.1, n_folds, 'Pooled', ha='right', va='center', fontsize=10, fontweight='bold')

    # Add vertical line at OR=1
    ax.axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.5)

    # Formatting
    ax.set_xlabel('Odds Ratio (Cluster 1 vs Cluster 0)', fontweight='bold')
    ax.set_ylabel('')
    ax.set_title('Forest Plot: Session-Level GEE Meta-Analysis', fontweight='bold', pad=20)
    ax.set_yticks([])
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.legend(loc='upper right')

    # Set x-axis limits
    all_ors = list(gee_results['GEE_OR']) + [pooled_or]
    all_cis = list(gee_results['GEE_OR_CI_Lower']) + list(gee_results['GEE_OR_CI_Upper']) + [pooled_ci_lower, pooled_ci_upper]
    x_min = min(all_cis) * 0.9
    x_max = max(all_cis) * 1.1
    ax.set_xlim([x_min, x_max])

    plt.tight_layout()
    save_path = os.path.join(META_DIR, 'forest_plot_session_level.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Saved forest plot to: {save_path}")


# =============================================================================
# Main Execution
# =============================================================================

def process_single_fold(fold_idx):
    """Process a single fold"""
    print(f"\n{'#'*80}")
    print(f"# PROCESSING FOLD {fold_idx}")
    print(f"{'#'*80}")

    # Load data
    data_path = os.path.join(DATA_DIR, f'fold{fold_idx}', 'train_with_clusters.csv')

    if not os.path.exists(data_path):
        print(f"ERROR: Data file not found: {data_path}")
        return None, None, None

    df = pd.read_csv(data_path)
    print(f"[OK] Loaded data: {len(df)} sessions, {df['Patient ID'].nunique()} patients")

    # Analysis 1: Within-patient consistency
    consistency_df = analyze_within_patient_consistency(df, fold_idx)

    # Analysis 2: Patient-level prevalence (100% consistent)
    patient_results = analyze_patient_level_prevalence(df, consistency_df, fold_idx)

    # Analysis 3: Session-level prevalence (GEE)
    session_results = analyze_session_level_prevalence(df, fold_idx)

    print(f"\n{'='*80}")
    print(f"Fold {fold_idx} processing completed successfully!")
    print(f"{'='*80}")

    return consistency_df, patient_results, session_results


def main():
    """Main execution function"""
    print("="*80)
    print("Prevalence Analysis for TIME Model")
    print("="*80)
    print(f"Number of folds: {N_FOLDS}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"IDH patient threshold: >={IDH_THRESHOLD*100:.0f}% sessions with IDH")
    print("="*80)

    # Process each fold
    consistency_results = []
    patient_results = []
    session_results = []

    for fold_idx in range(N_FOLDS):
        try:
            consistency_df, patient_df, session_df = process_single_fold(fold_idx)

            if consistency_df is not None:
                consistency_results.append(consistency_df)
            if patient_df is not None:
                patient_results.append(patient_df)
            if session_df is not None:
                session_results.append(session_df)

        except Exception as e:
            print(f"\nERROR processing fold {fold_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Meta-analysis
    if len(patient_results) > 0 or len(session_results) > 0:
        print(f"\n{'#'*80}")
        print("# META-ANALYSIS ACROSS ALL FOLDS")
        print(f"{'#'*80}")

        if len(patient_results) > 0:
            meta_analyze_patient_level(patient_results)

        if len(session_results) > 0:
            meta_analyze_session_level(session_results)

        print(f"\n{'='*80}")
        print("All analyses completed successfully!")
        print(f"{'='*80}")
        print(f"Results saved to:")
        print(f"  - Consistency analysis: {CONSISTENCY_DIR}")
        print(f"  - Patient-level analysis: {PATIENT_DIR}")
        print(f"  - Session-level analysis: {SESSION_DIR}")
        print(f"  - Meta-analysis: {META_DIR}")
        print(f"{'='*80}\n")
    else:
        print("\nERROR: No folds were processed successfully!")


if __name__ == "__main__":
    main()
