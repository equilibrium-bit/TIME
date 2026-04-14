# -*- coding: utf-8 -*-
"""
Clustering Results Summary and Visualization
============================================
This script loads and summarizes clustering results from all folds,
generates comprehensive tables and visualizations.

Author: Generated for TIME model project
Date: 2026-01-05
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse

# Configuration
OUTPUT_DIR = '/home/yangxiwen/tmp/TBME/results/cluster_analysis'
N_FOLDS = 5

# Set publication-quality font sizes
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14
})

# Set matplotlib backend for server
import matplotlib
matplotlib.use('Agg')


def load_all_results():
    """
    Load clustering results from all folds

    关键逻辑：
    - 每个配置在每个fold可能有多条记录（不同超参数）
    - 对于每个配置在每个fold，选择 Composite_Score 最高的那条记录

    Returns:
        df_all: Combined DataFrame with all results
    """
    col_names = [
        'Feature_Type', 'Space_Type', 'Algorithm', 'Fold',
        'SC', 'CH', 'DB', 'DI',
        'Composite_Score', 'Best_Params'
    ]

    all_dfs = []
    for fold_idx in range(N_FOLDS):
        result_file = os.path.join(OUTPUT_DIR, f'clustering_results_fold{fold_idx}.csv')
        if os.path.exists(result_file):
            try:
                df = pd.read_csv(result_file, names=col_names)

                # 检查文件是否为空
                if df.empty:
                    print(f"WARNING: Empty file: {result_file}")
                    continue

                # 检查是否有缺失值
                if df.isnull().any().any():
                    print(f"WARNING: File contains NaN values: {result_file}")
                    print(f"  Rows with NaN: {df.isnull().any(axis=1).sum()}")
                    df = df.dropna()
                    if df.empty:
                        print(f"  All rows removed, skipping this fold")
                        continue

                # 将 Fold 列从字符串 "Fold0" 转换为整数 0
                df['Fold'] = df['Fold'].str.replace('Fold', '').astype(int)

                # 对于每个配置，选择 Composite_Score 最高的记录
                group_cols = ['Feature_Type', 'Space_Type', 'Algorithm', 'Fold']
                df = df.loc[df.groupby(group_cols)['Composite_Score'].idxmax()]

                all_dfs.append(df)
                print(f"✓ Loaded: {result_file} ({len(df)} unique configurations)")

            except Exception as e:
                print(f"ERROR: Failed to load {result_file}: {e}")
                continue
        else:
            print(f"WARNING: File not found: {result_file}")

    if not all_dfs:
        print("ERROR: No valid result files found!")
        return None

    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\n✓ Total configurations loaded: {len(df_all)}")
    return df_all


def generate_summary_statistics(df_all):
    """
    Generate summary statistics across folds

    关键逻辑：
    - 理论上应该有 2 feature_types × 2 space_types × 4 algorithms = 16 个配置
    - 如果某个配置在某一折没有出现，说明聚类失败
    - 失败的fold，所有指标记为 0 分
    - 用所有5折的分数（包括失败的0分）计算均值和标准差

    Returns:
        df_summary: DataFrame with mean and std across folds
    """
    group_cols = ['Feature_Type', 'Space_Type', 'Algorithm']
    metric_cols = ['SC', 'CH', 'DB', 'DI', 'Composite_Score']

    print(f"\n{'='*80}")
    print("Computing statistics with failed folds counted as 0...")
    print(f"{'='*80}")

    # 定义理论上应该有的所有配置（基于 clustering_pipeline_5fold.py）
    feature_types = ['full', 'hematology']
    space_types = ['original', 'latent']
    algorithms = ['KMeans', 'DBSCAN', 'Hierarchical', 'GMM']

    # 生成所有理论配置
    all_theoretical_configs = []
    for feat in feature_types:
        for space in space_types:
            for algo in algorithms:
                all_theoretical_configs.append({
                    'Feature_Type': feat,
                    'Space_Type': space,
                    'Algorithm': algo
                })

    print(f"Total theoretical configurations: {len(all_theoretical_configs)}")
    print(f"  Feature types: {feature_types}")
    print(f"  Space types: {space_types}")
    print(f"  Algorithms: {algorithms}")

    # 获取实际出现的配置
    actual_configs = df_all[group_cols].drop_duplicates()
    print(f"Configurations found in data: {len(actual_configs)}")

    # 为每个理论配置创建完整的5折数据（包括失败的fold）
    results = []

    for config in all_theoretical_configs:
        feature_type = config['Feature_Type']
        space_type = config['Space_Type']
        algorithm = config['Algorithm']

        # 获取这个配置在所有fold的数据
        config_data = df_all[
            (df_all['Feature_Type'] == feature_type) &
            (df_all['Space_Type'] == space_type) &
            (df_all['Algorithm'] == algorithm)
        ]

        # 检查哪些fold有数据
        present_folds = set(config_data['Fold'].unique()) if not config_data.empty else set()
        all_folds = set(range(N_FOLDS))
        missing_folds = all_folds - present_folds

        # 为每个指标收集5折的数据（失败的fold记为0）
        fold_scores = {metric: [] for metric in metric_cols}

        for fold_idx in range(N_FOLDS):
            if fold_idx in present_folds:
                # 这一折有数据，使用实际值
                fold_data = config_data[config_data['Fold'] == fold_idx]
                for metric in metric_cols:
                    fold_scores[metric].append(fold_data[metric].values[0])
            else:
                # 这一折失败了，所有指标记为0
                for metric in metric_cols:
                    fold_scores[metric].append(0.0)

        # 计算均值和标准差
        result = {
            'Feature_Type': feature_type,
            'Space_Type': space_type,
            'Algorithm': algorithm,
            'N_Folds_Success': len(present_folds),
            'N_Folds_Failed': len(missing_folds),
            'Failed_Folds': str(sorted(list(missing_folds))) if missing_folds else '[]'
        }

        for metric in metric_cols:
            values = np.array(fold_scores[metric])
            result[f'{metric}_mean'] = values.mean()
            result[f'{metric}_std'] = values.std()

        results.append(result)

    df_summary = pd.DataFrame(results)

    # 统计失败情况
    print(f"\nSuccess rate statistics:")
    for n in range(N_FOLDS + 1):
        count = (df_summary['N_Folds_Success'] == n).sum()
        if count > 0:
            print(f"  {n}/{N_FOLDS} folds successful: {count} configurations")

    # 按 Composite_Score_mean 排序
    df_summary = df_summary.sort_values('Composite_Score_mean', ascending=False)

    print(f"\nTotal configurations in summary: {len(df_summary)}")
    print(f"{'='*80}\n")

    return df_summary


def print_top_results(df_summary, top_n=10):
    """
    Print top N clustering configurations
    """
    print("\n" + "="*140)
    print(f"TOP {top_n} CLUSTERING CONFIGURATIONS (by Composite Score)")
    print("="*140)
    print(f"{'Rank':<6}{'Feature':<12}{'Space':<10}{'Algorithm':<15}"
          f"{'Success':<10}{'SC':<12}{'Dunn':<12}{'DB':<12}{'CH':<14}{'Score':<12}")
    print("-"*140)

    for rank, (idx, row) in enumerate(df_summary.head(top_n).iterrows(), 1):
        success_str = f"{int(row['N_Folds_Success'])}/{N_FOLDS}"
        if row['N_Folds_Failed'] > 0:
            success_str += f"*"  # 标记有失败的配置

        print(f"{rank:<6}"
              f"{row['Feature_Type']:<12}"
              f"{row['Space_Type']:<10}"
              f"{row['Algorithm']:<15}"
              f"{success_str:<10}"
              f"{row['SC_mean']:.3f}±{row['SC_std']:.3f}  "
              f"{row['DI_mean']:.3f}±{row['DI_std']:.3f}  "
              f"{row['DB_mean']:.3f}±{row['DB_std']:.3f}  "
              f"{row['CH_mean']:.1f}±{row['CH_std']:.1f}    "
              f"{row['Composite_Score_mean']:.3f}±{row['Composite_Score_std']:.3f}")

    print("="*140)
    print("Note: * indicates configurations with failed folds (counted as 0)")
    print("="*140 + "\n")


def create_comparison_plots(df_summary, df_all):
    """
    Create visualization comparing different configurations
    """
    print("\nGenerating comparison plots...")

    # 1. Composite Score by Algorithm
    fig, ax = plt.subplots(figsize=(14, 8))

    # Prepare data for grouped bar plot
    algorithms = df_summary['Algorithm'].unique()
    feature_types = df_summary['Feature_Type'].unique()
    space_types = df_summary['Space_Type'].unique()

    x = np.arange(len(algorithms))
    width = 0.2

    offsets = [-1.5, -0.5, 0.5, 1.5]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    idx = 0
    for feat in feature_types:
        for space in space_types:
            subset = df_summary[(df_summary['Feature_Type'] == feat) &
                               (df_summary['Space_Type'] == space)]

            means = []
            stds = []
            for algo in algorithms:
                row = subset[subset['Algorithm'] == algo]
                if not row.empty:
                    means.append(row['Composite_Score_mean'].values[0])
                    stds.append(row['Composite_Score_std'].values[0])
                else:
                    means.append(0)
                    stds.append(0)

            label = f"{feat}_{space}"
            ax.bar(x + offsets[idx]*width, means, width,
                  yerr=stds, label=label, alpha=0.8, color=colors[idx],
                  capsize=3)
            idx += 1

    ax.set_xlabel('Clustering Algorithm', fontweight='bold')
    ax.set_ylabel('Composite Score', fontweight='bold')
    ax.set_title('Clustering Performance Comparison Across Configurations',
                fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=45, ha='right')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'clustering_comparison_by_algorithm.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: clustering_comparison_by_algorithm.png")

    # 2. Heatmap of Composite Scores
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for idx, feat in enumerate(feature_types):
        subset = df_summary[df_summary['Feature_Type'] == feat]
        pivot = subset.pivot_table(values='Composite_Score_mean',
                                   index='Algorithm',
                                   columns='Space_Type')

        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd',
                   ax=axes[idx], cbar_kws={'label': 'Composite Score'},
                   linewidths=0.5, linecolor='gray')
        axes[idx].set_title(f'Feature Type: {feat}', fontweight='bold', pad=15)
        axes[idx].set_xlabel('Space Type', fontweight='bold')
        axes[idx].set_ylabel('Algorithm', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'clustering_heatmap.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: clustering_heatmap.png")

    # 3. Metric Comparison for Top Configuration
    top_config = df_summary.iloc[0]
    metrics = ['SC', 'CH', 'DB', 'DI']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        # Get all folds data for top configuration
        top_data = df_all[
            (df_all['Feature_Type'] == top_config['Feature_Type']) &
            (df_all['Space_Type'] == top_config['Space_Type']) &
            (df_all['Algorithm'] == top_config['Algorithm'])
        ]

        values = top_data[metric].values
        folds = top_data['Fold'].values

        axes[idx].bar(range(len(folds)), values, color='steelblue', alpha=0.8)
        axes[idx].axhline(y=values.mean(), color='r', linestyle='--',
                         linewidth=2, label=f'Mean: {values.mean():.3f}')
        axes[idx].set_xlabel('Fold', fontweight='bold')
        axes[idx].set_ylabel(metric, fontweight='bold')
        axes[idx].set_title(f'{metric} across Folds (Best Config)', fontweight='bold')
        axes[idx].set_xticks(range(len(folds)))
        axes[idx].set_xticklabels(folds)
        axes[idx].legend()
        axes[idx].grid(axis='y', alpha=0.3, linestyle='--')

    plt.suptitle(f"Best Configuration: {top_config['Feature_Type']} + "
                f"{top_config['Space_Type']} + {top_config['Algorithm']}",
                fontsize=18, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_config_metrics_across_folds.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: best_config_metrics_across_folds.png")


def save_summary_tables(df_summary):
    """
    Save summary tables to CSV
    """
    print("\nSaving summary tables...")

    # Full summary
    summary_path = os.path.join(OUTPUT_DIR, 'clustering_summary.csv')
    df_summary.to_csv(summary_path, index=False)
    print(f"  Saved: clustering_summary.csv")

    # Top 20 configurations
    top20_path = os.path.join(OUTPUT_DIR, 'clustering_top20.csv')
    df_summary.head(20).to_csv(top20_path, index=False)
    print(f"  Saved: clustering_top20.csv")

    # 生成失败配置报告
    generate_failure_report(df_summary)


def generate_failure_report(df_summary):
    """
    Generate a report of configurations that failed in some folds
    """
    print("\nGenerating failure report...")

    # 找出有失败fold的配置
    failed_configs = df_summary[df_summary['N_Folds_Failed'] > 0].copy()

    if not failed_configs.empty:
        # 选择关键列
        report_cols = ['Feature_Type', 'Space_Type', 'Algorithm',
                      'N_Folds_Success', 'N_Folds_Failed', 'Failed_Folds',
                      'Composite_Score_mean', 'Composite_Score_std']

        failure_path = os.path.join(OUTPUT_DIR, 'clustering_failures.csv')
        failed_configs[report_cols].to_csv(failure_path, index=False)
        print(f"  Saved: clustering_failures.csv ({len(failed_configs)} configurations with failures)")

        # 打印失败统计
        print(f"\n{'='*80}")
        print("FAILURE STATISTICS")
        print(f"{'='*80}")
        print(f"Total configurations: {len(df_summary)}")
        print(f"Configurations with all 5 folds successful: {(df_summary['N_Folds_Failed'] == 0).sum()}")
        print(f"Configurations with failures: {len(failed_configs)}")
        print(f"\nBreakdown by success count:")
        for n in range(N_FOLDS + 1):
            count = (df_summary['N_Folds_Success'] == n).sum()
            if count > 0:
                print(f"  {n}/{N_FOLDS} folds successful: {count} configurations")
        print(f"{'='*80}\n")
    else:
        print("  ✓ All configurations successful in all folds!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_n', type=int, default=10,
                       help='Number of top configurations to display')
    args = parser.parse_args()

    print("="*80)
    print("Clustering Results Summary")
    print("="*80)

    # Load all results
    df_all = load_all_results()
    if df_all is None:
        return

    # Generate summary statistics
    df_summary = generate_summary_statistics(df_all)

    if df_summary.empty:
        print("ERROR: No valid configurations!")
        return

    # Print top results
    print_top_results(df_summary, top_n=args.top_n)

    # Create visualizations
    create_comparison_plots(df_summary, df_all)

    # Save tables
    save_summary_tables(df_summary)

    print("\n" + "="*80)
    print("Summary Complete!")
    print(f"All results saved to: {OUTPUT_DIR}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
