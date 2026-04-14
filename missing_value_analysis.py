# -*- coding: utf-8 -*-
"""
Missing Value Analysis Script for IDH Data
==========================================
This script performs comprehensive missing value analysis for the reviewer's concern
about preprocessing-induced errors.

Output:
- Missing value statistics table (CSV and LaTeX)
- Visualization plots (PNG)
- Detailed analysis report (TXT)
"""
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for publication-quality plots
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('seaborn-whitegrid')
    except:
        plt.style.use('default')
sns.set_palette("husl")

# File paths
DATA_PATH = r"/home/yangxiwen/tmp/TBME/data/IDH_data_pre_dialysis.csv"
OUTPUT_DIR = Path(r"/home/yangxiwen/tmp/TBME/results/missing_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load the dataset"""
    print("=" * 70)
    print("Loading data...")
    print("=" * 70)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]} records × {df.shape[1]} features")
    print(f"Total cells: {df.shape[0] * df.shape[1]:,}")
    return df


def calculate_missing_statistics(df):
    """Calculate comprehensive missing value statistics"""
    print("\n" + "=" * 70)
    print("Calculating missing value statistics...")
    print("=" * 70)

    # Overall statistics
    total_cells = df.shape[0] * df.shape[1]
    total_missing = df.isnull().sum().sum()
    overall_missing_rate = (total_missing / total_cells) * 100

    # Per-feature statistics
    missing_stats = pd.DataFrame({
        'Feature': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Rate_%': (df.isnull().sum().values / len(df)) * 100,
        'Non_Missing_Count': df.notnull().sum().values,
        'Data_Type': df.dtypes.values
    })

    # Sort by missing rate
    missing_stats = missing_stats.sort_values('Missing_Rate_%', ascending=False)

    # Add categories
    def categorize_missing_rate(rate):
        if rate == 0:
            return 'Complete (0%)'
        elif rate < 5:
            return 'Low (<5%)'
        elif rate < 10:
            return 'Medium (5-10%)'
        elif rate < 20:
            return 'High (10-20%)'
        else:
            return 'Very High (≥20%)'

    missing_stats['Category'] = missing_stats['Missing_Rate_%'].apply(categorize_missing_rate)

    # Summary by category
    category_summary = missing_stats.groupby('Category').agg({
        'Feature': 'count',
        'Missing_Rate_%': ['mean', 'min', 'max']
    }).round(2)
    category_summary.columns = ['Feature_Count', 'Avg_Missing_Rate_%', 'Min_Missing_Rate_%', 'Max_Missing_Rate_%']

    # Print summary
    print(f"\n[Overall Missing Value Summary]")
    print(f"   Total missing cells: {total_missing:,} / {total_cells:,}")
    print(f"   Overall missing rate: {overall_missing_rate:.2f}%")
    print(f"\n[Features by Missing Rate Category]")
    print(category_summary.to_string())

    # Top 10 features with highest missing rates
    print(f"\n[Top 10 Features with Highest Missing Rates]")
    print(missing_stats[['Feature', 'Missing_Count', 'Missing_Rate_%']].head(10).to_string(index=False))

    return missing_stats, overall_missing_rate, category_summary


def analyze_missing_patterns(df, missing_stats):
    """Analyze missing value patterns and correlations"""
    print("\n" + "=" * 70)
    print("Analyzing missing value patterns...")
    print("=" * 70)

    # Features with ANY missing values
    features_with_missing = missing_stats[missing_stats['Missing_Count'] > 0]['Feature'].tolist()

    if len(features_with_missing) == 0:
        print("[OK] No missing values detected in the dataset!")
        return None, None

    # Missing pattern co-occurrence
    print(f"\n[Info] Found {len(features_with_missing)} features with missing values")

    # Check if missing values occur together (correlation)
    missing_indicator = df[features_with_missing].isnull().astype(int)
    missing_corr = None
    high_corr_pairs = []

    if len(features_with_missing) > 1:
        missing_corr = missing_indicator.corr()

        # Find highly correlated missing patterns (>0.5)
        for i in range(len(missing_corr.columns)):
            for j in range(i+1, len(missing_corr.columns)):
                if abs(missing_corr.iloc[i, j]) > 0.5:
                    high_corr_pairs.append({
                        'Feature_1': missing_corr.columns[i],
                        'Feature_2': missing_corr.columns[j],
                        'Correlation': missing_corr.iloc[i, j]
                    })

        # Sort by correlation strength
        high_corr_pairs = sorted(high_corr_pairs, key=lambda x: abs(x['Correlation']), reverse=True)

        if high_corr_pairs:
            print(f"\n[Warning] Found {len(high_corr_pairs)} pairs of features with correlated missing patterns (|r| > 0.5):")
            for pair in high_corr_pairs[:10]:  # Show top 10
                print(f"   - {pair['Feature_1']} <-> {pair['Feature_2']}: {pair['Correlation']:.3f}")

            # Save correlation pairs to CSV
            pairs_df = pd.DataFrame(high_corr_pairs)
            pairs_csv_path = OUTPUT_DIR / "missing_pattern_correlations.csv"
            pairs_df.to_csv(pairs_csv_path, index=False, encoding='utf-8-sig')
            print(f"\n[Saved] Missing pattern correlations: {pairs_csv_path}")

    # Samples with missing values
    samples_with_missing = df[features_with_missing].isnull().any(axis=1).sum()
    samples_missing_rate = (samples_with_missing / len(df)) * 100
    print(f"\n[Samples] Samples with at least one missing value: {samples_with_missing:,} ({samples_missing_rate:.2f}%)")

    return features_with_missing, missing_corr


def plot_missing_overview(missing_stats, overall_missing_rate):
    """Create overview visualization of missing values"""
    print("\n" + "=" * 70)
    print("Creating missing value overview plots...")
    print("=" * 70)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Missing Value Analysis Overview', fontsize=16, fontweight='bold')

    # 1. Missing rate by category (pie chart)
    ax1 = axes[0, 0]
    category_counts = missing_stats['Category'].value_counts()
    colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#9b59b6']
    ax1.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%',
            startangle=90, colors=colors)
    ax1.set_title('Distribution of Features by Missing Rate Category', fontweight='bold')

    # 2. Top 20 features with missing values (bar plot)
    ax2 = axes[0, 1]
    top20_missing = missing_stats[missing_stats['Missing_Rate_%'] > 0].head(20)
    if len(top20_missing) > 0:
        bars = ax2.barh(range(len(top20_missing)), top20_missing['Missing_Rate_%'])
        ax2.set_yticks(range(len(top20_missing)))
        ax2.set_yticklabels(top20_missing['Feature'], fontsize=8)
        ax2.set_xlabel('Missing Rate (%)', fontweight='bold')
        ax2.set_title('Top 20 Features with Highest Missing Rates', fontweight='bold')
        ax2.invert_yaxis()

        # Color bars by severity
        for i, (bar, rate) in enumerate(zip(bars, top20_missing['Missing_Rate_%'])):
            if rate >= 20:
                bar.set_color('#e74c3c')
            elif rate >= 10:
                bar.set_color('#f39c12')
            elif rate >= 5:
                bar.set_color('#3498db')
            else:
                bar.set_color('#2ecc71')
    else:
        ax2.text(0.5, 0.5, 'No missing values detected',
                ha='center', va='center', fontsize=12)
        ax2.set_title('Top 20 Features with Highest Missing Rates', fontweight='bold')

    # 3. Missing rate distribution (histogram)
    ax3 = axes[1, 0]
    missing_rates = missing_stats[missing_stats['Missing_Rate_%'] > 0]['Missing_Rate_%']
    if len(missing_rates) > 0:
        ax3.hist(missing_rates, bins=20, color='#3498db', alpha=0.7, edgecolor='black')
        ax3.axvline(missing_rates.mean(), color='red', linestyle='--',
                   label=f'Mean: {missing_rates.mean():.2f}%')
        ax3.axvline(missing_rates.median(), color='green', linestyle='--',
                   label=f'Median: {missing_rates.median():.2f}%')
        ax3.set_xlabel('Missing Rate (%)', fontweight='bold')
        ax3.set_ylabel('Number of Features', fontweight='bold')
        ax3.set_title('Distribution of Missing Rates', fontweight='bold')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No missing values detected',
                ha='center', va='center', fontsize=12)
        ax3.set_title('Distribution of Missing Rates', fontweight='bold')

    # 4. Summary statistics (text box)
    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_text = f"""
    MISSING VALUE SUMMARY
    {'='*40}

    Overall Statistics:
    - Total features: {len(missing_stats)}
    - Features with missing: {len(missing_stats[missing_stats['Missing_Rate_%'] > 0])}
    - Overall missing rate: {overall_missing_rate:.2f}%

    Category Breakdown:
    - Complete (0%): {len(missing_stats[missing_stats['Missing_Rate_%'] == 0])}
    - Low (<5%): {len(missing_stats[(missing_stats['Missing_Rate_%'] > 0) & (missing_stats['Missing_Rate_%'] < 5)])}
    - Medium (5-10%): {len(missing_stats[(missing_stats['Missing_Rate_%'] >= 5) & (missing_stats['Missing_Rate_%'] < 10)])}
    - High (10-20%): {len(missing_stats[(missing_stats['Missing_Rate_%'] >= 10) & (missing_stats['Missing_Rate_%'] < 20)])}
    - Very High (>=20%): {len(missing_stats[missing_stats['Missing_Rate_%'] >= 20])}

    Recommendations:
    [OK] Missing rate < 5%: Simple imputation acceptable
    [Warning] Missing rate 5-10%: Verify imputation impact
    [Alert] Missing rate >= 10%: Consider advanced methods
    """

    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    output_path = OUTPUT_DIR / "missing_value_overview.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[Saved] Overview plot: {output_path}")
    plt.close()


def plot_missing_pattern_correlation(missing_corr, features_with_missing):
    """Create correlation heatmap of missing patterns"""
    print("\n" + "=" * 70)
    print("Creating missing pattern correlation heatmap...")
    print("=" * 70)

    if missing_corr is None or len(features_with_missing) <= 1:
        print("[Info] Not enough features with missing values for correlation analysis")
        return

    # Create a larger figure for better readability
    n_features = len(features_with_missing)
    fig_size = max(12, n_features * 0.3)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Plot correlation heatmap
    sns.heatmap(missing_corr, annot=False, cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={'label': 'Correlation Coefficient'},
                xticklabels=features_with_missing, yticklabels=features_with_missing, ax=ax)

    ax.set_title('Missing Pattern Correlation Matrix\n(Correlation between missingness of features)',
                 fontweight='bold', fontsize=14, pad=20)
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "missing_pattern_correlation_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[Saved] Missing pattern correlation heatmap: {output_path}")
    plt.close()


def plot_missing_heatmap(df, missing_stats):
    """Create heatmap of missing values for ALL features with missing data"""
    print("\n" + "=" * 70)
    print("Creating missing value heatmap for ALL features...")
    print("=" * 70)

    # Select ALL features with missing values
    features_with_missing = missing_stats[missing_stats['Missing_Rate_%'] > 0]['Feature'].tolist()

    if len(features_with_missing) == 0:
        print("[OK] No missing values to visualize")
        return

    # Use ALL features with missing values
    features_to_plot = features_with_missing

    # Sample up to 1000 records for visualization
    sample_size = min(1000, len(df))
    df_sample = df[features_to_plot].sample(n=sample_size, random_state=42)

    # Create missing indicator matrix
    missing_matrix = df_sample.isnull().astype(int)

    # Adjust figure size based on number of features
    height = max(12, len(features_to_plot) * 0.25)
    fig, ax = plt.subplots(figsize=(14, height))

    sns.heatmap(missing_matrix.T, cmap=['#2ecc71', '#e74c3c'],
                cbar_kws={'label': 'Missing (1) vs Present (0)'},
                yticklabels=features_to_plot, xticklabels=False, ax=ax)
    ax.set_title(f'Missing Value Heatmap (All {len(features_to_plot)} Features with Missing Data, {sample_size} Samples)',
                fontweight='bold', fontsize=14)
    ax.set_xlabel('Sample Index', fontweight='bold')
    ax.set_ylabel('Features', fontweight='bold')
    plt.yticks(fontsize=7)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "missing_value_heatmap_all_features.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[Saved] Complete heatmap (all features): {output_path}")
    plt.close()

    # Also create a top 30 version for quick reference
    if len(features_with_missing) > 30:
        features_top30 = features_with_missing[:30]
        df_sample_top30 = df[features_top30].sample(n=sample_size, random_state=42)
        missing_matrix_top30 = df_sample_top30.isnull().astype(int)

        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(missing_matrix_top30.T, cmap=['#2ecc71', '#e74c3c'],
                    cbar_kws={'label': 'Missing (1) vs Present (0)'},
                    yticklabels=features_top30, xticklabels=False, ax=ax)
        ax.set_title(f'Missing Value Heatmap (Top 30 Features, {sample_size} Samples)',
                    fontweight='bold', fontsize=14)
        ax.set_xlabel('Sample Index', fontweight='bold')
        ax.set_ylabel('Features', fontweight='bold')
        plt.yticks(fontsize=8)

        plt.tight_layout()
        output_path_top30 = OUTPUT_DIR / "missing_value_heatmap_top30.png"
        plt.savefig(output_path_top30, dpi=300, bbox_inches='tight')
        print(f"[Saved] Top 30 heatmap: {output_path_top30}")
        plt.close()


def save_results(missing_stats, overall_missing_rate, category_summary):
    """Save analysis results to files"""
    print("\n" + "=" * 70)
    print("Saving results...")
    print("=" * 70)

    # 1. Save full statistics table (CSV)
    csv_path = OUTPUT_DIR / "missing_value_statistics.csv"
    missing_stats.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"[Saved] Full statistics: {csv_path}")

    # 2. Save category summary (CSV)
    category_csv_path = OUTPUT_DIR / "missing_category_summary.csv"
    category_summary.to_csv(category_csv_path, encoding='utf-8-sig')
    print(f"[Saved] Category summary: {category_csv_path}")

    # 3. Save LaTeX tables for features with missing > 0
    features_with_missing = missing_stats[missing_stats['Missing_Rate_%'] > 0]
    if len(features_with_missing) > 0:
        # 3a. Complete table with ALL features
        latex_table_all = features_with_missing[['Feature', 'Missing_Count', 'Missing_Rate_%', 'Category']]
        latex_path_all = OUTPUT_DIR / "missing_value_table_all_features.tex"
        with open(latex_path_all, 'w', encoding='utf-8') as f:
            f.write("% LaTeX table - ALL features with missing values\n")
            f.write("% Use this for comprehensive supplementary materials\n\n")
            f.write("\\begin{longtable}{@{}lrrl@{}}\n")
            f.write("\\caption{All Features with Missing Values (Sorted by Missing Rate)} \\\\\n")
            f.write("\\toprule\n")
            f.write("Feature & Missing Count & Missing Rate (\\%) & Category \\\\\n")
            f.write("\\midrule\n")
            f.write("\\endfirsthead\n")
            f.write("\\multicolumn{4}{c}{{\\bfseries \\tablename\\ \\thetable{} -- continued from previous page}} \\\\\n")
            f.write("\\toprule\n")
            f.write("Feature & Missing Count & Missing Rate (\\%) & Category \\\\\n")
            f.write("\\midrule\n")
            f.write("\\endhead\n")
            f.write("\\midrule\n")
            f.write("\\multicolumn{4}{r}{{Continued on next page}} \\\\\n")
            f.write("\\midrule\n")
            f.write("\\endfoot\n")
            f.write("\\bottomrule\n")
            f.write("\\endlastfoot\n")

            for _, row in latex_table_all.iterrows():
                f.write(f"{row['Feature']} & {int(row['Missing_Count'])} & {row['Missing_Rate_%']:.2f} & {row['Category']} \\\\\n")

            f.write("\\end{longtable}\n")
        print(f"[Saved] Complete LaTeX table (all features): {latex_path_all}")

        # 3b. Top 20 table for quick reference
        latex_table_top20 = features_with_missing[['Feature', 'Missing_Count', 'Missing_Rate_%', 'Category']].head(20)
        latex_path_top20 = OUTPUT_DIR / "missing_value_table_top20.tex"
        with open(latex_path_top20, 'w', encoding='utf-8') as f:
            f.write("% LaTeX table - Top 20 features with missing values\n")
            f.write("% Use this for quick reference\n\n")
            f.write(latex_table_top20.to_latex(index=False, float_format="%.2f",
                                        caption="Top 20 Features with Missing Values",
                                        label="tab:missing_values"))
        print(f"[Saved] Top 20 LaTeX table: {latex_path_top20}")

    # 4. Save comprehensive report (TXT)
    report_path = OUTPUT_DIR / "missing_value_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("COMPREHENSIVE MISSING VALUE ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Generated for: {DATA_PATH}\n")
        f.write(f"Total Records: {len(missing_stats)}\n")
        f.write(f"Total Features: {len(missing_stats)}\n")
        f.write(f"Overall Missing Rate: {overall_missing_rate:.4f}%\n\n")

        f.write("=" * 80 + "\n")
        f.write("1. CATEGORY SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(category_summary.to_string())
        f.write("\n\n")

        f.write("=" * 80 + "\n")
        f.write("2. TOP 20 FEATURES WITH HIGHEST MISSING RATES\n")
        f.write("=" * 80 + "\n")
        f.write(missing_stats[['Feature', 'Missing_Count', 'Missing_Rate_%', 'Category']].head(20).to_string(index=False))
        f.write("\n\n")

        f.write("=" * 80 + "\n")
        f.write("3. COMPLETE FEATURES (No Missing Values)\n")
        f.write("=" * 80 + "\n")
        complete_features = missing_stats[missing_stats['Missing_Rate_%'] == 0]['Feature'].tolist()
        f.write(f"Total: {len(complete_features)} features\n")
        for i, feat in enumerate(complete_features[:50], 1):  # Show first 50
            f.write(f"  {i}. {feat}\n")
        if len(complete_features) > 50:
            f.write(f"  ... and {len(complete_features) - 50} more\n")
        f.write("\n\n")

        f.write("=" * 80 + "\n")
        f.write("4. RECOMMENDATIONS FOR REVIEWER RESPONSE\n")
        f.write("=" * 80 + "\n")
        f.write(f"""
Based on the analysis:

1. Overall missing rate is {overall_missing_rate:.2f}%, which is {'LOW' if overall_missing_rate < 5 else 'MODERATE' if overall_missing_rate < 10 else 'HIGH'}.

2. {len(missing_stats[missing_stats['Missing_Rate_%'] == 0])} features ({len(missing_stats[missing_stats['Missing_Rate_%'] == 0])/len(missing_stats)*100:.1f}%) have no missing values.

3. {len(missing_stats[(missing_stats['Missing_Rate_%'] > 0) & (missing_stats['Missing_Rate_%'] < 5)])} features have <5% missing rate - simple imputation is acceptable.

4. For features with ≥5% missing rate, consider mentioning:
   - Sensitivity analysis comparing different imputation methods
   - Impact assessment on model performance
   - Clinical justification for the imputation strategy

Suggested text for paper:
"Missing value analysis revealed an overall missing rate of {overall_missing_rate:.2f}%
across all features. Among the {len(missing_stats)} features, {len(missing_stats[missing_stats['Missing_Rate_%'] == 0])}
({len(missing_stats[missing_stats['Missing_Rate_%'] == 0])/len(missing_stats)*100:.1f}%) were complete without missing values.
For features with missing data, {len(missing_stats[(missing_stats['Missing_Rate_%'] > 0) & (missing_stats['Missing_Rate_%'] < 5)])}
features showed low missing rates (<5%), where simple mean/mode imputation is
considered acceptable and introduces minimal bias [cite relevant literature]."
        """)

    print(f"[Saved] Comprehensive report: {report_path}")
    print(f"\n[Output] All results saved to: {OUTPUT_DIR}")


def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print(" " * 15 + "MISSING VALUE ANALYSIS")
    print(" " * 10 + "For Supplementary Material")
    print("=" * 70)

    # Load data
    df = load_data()

    # Calculate statistics
    missing_stats, overall_missing_rate, category_summary = calculate_missing_statistics(df)

    # Analyze patterns
    features_with_missing, missing_corr = analyze_missing_patterns(df, missing_stats)

    # Create visualizations
    plot_missing_overview(missing_stats, overall_missing_rate)
    plot_missing_heatmap(df, missing_stats)

    # Create missing pattern correlation heatmap
    if missing_corr is not None:
        plot_missing_pattern_correlation(missing_corr, features_with_missing)

    # Save results
    save_results(missing_stats, overall_missing_rate, category_summary)

    print("\n" + "=" * 70)
    print("[COMPLETE] Analysis complete!")
    print("=" * 70)
    print(f"\n[Summary]")
    print(f"   - Overall missing rate: {overall_missing_rate:.2f}%")
    print(f"   - Features with missing: {len(missing_stats[missing_stats['Missing_Rate_%'] > 0])}/{len(missing_stats)}")
    print(f"   - Results directory: {OUTPUT_DIR}")
    print("\n[Generated Files]")
    print("   CSV:")
    print("     - missing_value_statistics.csv (all features)")
    print("     - missing_category_summary.csv")
    print("     - missing_pattern_correlations.csv (correlated missing patterns)")
    print("   LaTeX:")
    print("     - missing_value_table_all_features.tex (ALL features)")
    print("     - missing_value_table_top20.tex (top 20)")
    print("   Plots:")
    print("     - missing_value_overview.png")
    print("     - missing_value_heatmap_all_features.png (ALL features)")
    print("     - missing_value_heatmap_top30.png (top 30)")
    print("     - missing_pattern_correlation_heatmap.png")
    print("   Report:")
    print("     - missing_value_report.txt")
    print("\n[Next Steps]")
    print("   1. Review the generated plots and tables")
    print("   2. Use missing_value_table_all_features.tex for supplementary materials")
    print("   3. Include visualizations in your supplementary material")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
