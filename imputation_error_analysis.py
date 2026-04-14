import matplotlib

from utils.util import analyze_dataframe_columns

matplotlib.use('Agg')  # 使用非交互式后端
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, recall_score, precision_score,f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from sklearn.preprocessing import StandardScaler
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans', 'DejaVu Sans', 'sans-serif']
warnings.filterwarnings('ignore')

# ==================== 配置参数区 ====================
# 请根据您的实际情况修改以下参数
BASE_PATH = "/home/yangxiwen/tmp/TBME/data/imputed_data"
TARGET_COLUMN = "hypotension"
METHODS = ['BCGNN', 'Diffputer', 'mean', 'median', 'mode',
           'knn', 'randomforest', 'bayes', 'PIMMS']
FOLDS = [0, 1, 2, 3, 4]
METRICS = {
    'Accuracy': accuracy_score,
    'Balanced Accuracy': balanced_accuracy_score,
    'MCC': matthews_corrcoef,
    'ROC AUC': roc_auc_score,
    'PR AUC': average_precision_score,
    'F1 Score': f1_score,
    'Recall': recall_score,
    'Precision': precision_score
}
CONFIDENCE_LEVEL = 0.95  # 95%置信区间
RANDOM_STATE = 42
OUTPUT_DIR = r"/home/yangxiwen/tmp/TBME/results/data_imputation/imputation_evaluation_results"


# ==================== 核心功能函数 ====================
def load_data(base_path, method, fold):
    """加载指定方法和折数的数据"""
    train_path = Path(base_path) / method / f"imputed_train_fold{fold}.csv"
    val_path = Path(base_path) / method / f"imputed_val_fold{fold}.csv"

    try:
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        train_df = train_df.iloc[:,2:]
        val_df = val_df.iloc[:,2:]
        return train_df, val_df, None
    except Exception as e:
        return None, None, f"Error loading {method} fold {fold}: {e}"


def evaluate_model(train_df, val_df, column_types, target_col, metrics):
    """
    训练逻辑回归模型并评估性能（支持连续特征Z-score归一化）

    参数:
        train_df: 训练集DataFrame
        val_df: 验证集DataFrame
        column_types: list, 特征列的类型列表 ['continuous', 'categorical', ...]
                      长度应等于 len(train_df.columns) - 1 (不含目标列)
        target_col: str, 目标列名
        metrics: dict, {指标名: 评估函数}

    返回:
        results: dict, 评估结果
        error: str or None, 错误信息
    """
    if train_df is None or val_df is None:
        return None, "Data is None"

    if target_col not in train_df.columns or target_col not in val_df.columns:
        return None, f"Target column '{target_col}' not found in data"

    # 准备数据（分离特征和目标）
    feature_cols = [col for col in train_df.columns if col != target_col]
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].values
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].values

    # 验证column_types长度
    if len(column_types) != len(feature_cols):
        return None, f"column_types长度({len(column_types)})与特征列数({len(feature_cols)})不匹配"

    # 检查标签分布
    if len(np.unique(y_train)) < 2:
        return None, "Training data has only one class"
    if len(np.unique(y_val)) < 2:
        return None, "Validation data has only one class"

    # 对连续特征进行Z-score归一化
    continuous_col_indices = [i for i, col_type in enumerate(column_types)
                              if col_type == 'continuous']

    if continuous_col_indices:
        # 只在训练集上fit，避免数据泄露
        scaler = StandardScaler()
        X_train.iloc[:, continuous_col_indices] = scaler.fit_transform(
            X_train.iloc[:, continuous_col_indices]
        )
        # 用训练集的统计量转换验证集
        X_val.iloc[:, continuous_col_indices] = scaler.transform(
            X_val.iloc[:, continuous_col_indices]
        )

    # 转换为numpy数组
    X_train_values = X_train.values
    X_val_values = X_val.values

    # 训练逻辑回归
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_values, y_train)

    # 预测
    y_pred = model.predict(X_val_values)
    y_pred_proba = model.predict_proba(X_val_values)[:, 1]

    # 计算指标
    results = {}
    for metric_name, metric_func in metrics.items():
        try:
            if metric_name in ['ROC AUC', 'PR AUC']:
                score = metric_func(y_val, y_pred_proba)
            else:
                score = metric_func(y_val, y_pred)
            results[metric_name] = score
        except Exception as e:
            results[metric_name] = np.nan

    return results, None


def compute_confidence_interval(data, confidence=0.95):
    """计算置信区间"""
    if len(data) == 0 or all(np.isnan(data)):
        return np.nan, np.nan

    # 移除NaN值
    clean_data = np.array([x for x in data if not np.isnan(x)])
    if len(clean_data) == 0:
        return np.nan, np.nan

    mean = np.mean(clean_data)
    sem = stats.sem(clean_data)  # 标准误差

    if sem == 0 or len(clean_data) == 1:
        return mean, mean

    # t分布临界值
    h = sem * stats.t.ppf((1 + confidence) / 2., len(clean_data) - 1)
    return mean - h, mean + h


# ==================== 主评估流程 ====================
def main():
    # 创建输出目录
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)
    df = pd.read_csv(r'/home/yangxiwen/tmp/TBME/data/IDH_data_pre_dialysis_only.csv')
    df = df.iloc[:, 2:-1]
    column_types, categorical_counts = analyze_dataframe_columns(df)
    print("=" * 60)
    print("开始填补方法评估...")
    print(f"方法列表: {METHODS}")
    print(f"折数: {FOLDS}")
    print(f"性能指标: {list(METRICS.keys())}")
    print("=" * 60)

    # 存储所有结果
    all_results = []

    # 遍历每个方法和每个折数
    for method in METHODS:
        print(f"\n【正在评估方法: {method}】")
        method_results = {'method': method}

        for fold in FOLDS:
            print(f"  - 处理第 {fold} 折...")
            train_df, val_df, error = load_data(BASE_PATH, method, fold)

            if error:
                print(f"    警告: {error}")
                # 创建空结果
                for metric_name in METRICS.keys():
                    key = f"{metric_name}_fold{fold}"
                    method_results[key] = np.nan
                continue

            # 评估模型
            results, error = evaluate_model(train_df, val_df, column_types, TARGET_COLUMN, METRICS)

            if error:
                print(f"    警告: {error}")
                for metric_name in METRICS.keys():
                    key = f"{metric_name}_fold{fold}"
                    method_results[key] = np.nan
            else:
                for metric_name, score in results.items():
                    key = f"{metric_name}_fold{fold}"
                    method_results[key] = score

        all_results.append(method_results)

    # 转换为DataFrame
    results_df = pd.DataFrame(all_results)

    # 计算每个方法的统计摘要和置信区间
    summary_data = []
    ci_data = {}

    print("\n【计算统计摘要】")
    for metric_name in METRICS.keys():
        print(f"  - 计算 {metric_name} 的置信区间...")
        metric_cols = [f"{metric_name}_fold{i}" for i in FOLDS]

        ci_data[metric_name] = {}
        for _, row in results_df.iterrows():
            method = row['method']
            scores = [row[col] for col in metric_cols]

            # 计算均值
            mean_score = np.nanmean(scores)

            # 计算置信区间
            ci_lower, ci_upper = compute_confidence_interval(scores, CONFIDENCE_LEVEL)

            ci_data[metric_name][method] = {
                'mean': mean_score,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'all_scores': scores
            }

    # 生成汇总表格
    print("\n【生成汇总表格】")
    summary_rows = []

    for metric_name in METRICS.keys():
        for method in METHODS:
            data = ci_data[metric_name][method]
            summary_rows.append({
                'Metric': metric_name,
                'Method': method,
                'Mean': data['mean'],
                'CI_Lower': data['ci_lower'],
                'CI_Upper': data['ci_upper'],
                '95% CI': f"{data['mean']:.4f} [{data['ci_lower']:.4f}, {data['ci_upper']:.4f}]"
            })

    summary_df = pd.DataFrame(summary_rows)

    # 保存详细结果
    results_df.to_csv(output_path / "detailed_results.csv", index=False)
    summary_df.to_csv(output_path / "performance_summary.csv", index=False)

    print(f"  - 详细结果已保存: {output_path / 'detailed_results.csv'}")
    print(f"  - 汇总表格已保存: {output_path / 'performance_summary.csv'}")

    # 生成Nature风格箱型图
    print("\n【生成Nature风格箱型图】")
    create_nature_boxplot(ci_data, output_path / "performance_boxplot.png")

    print("\n" + "=" * 60)
    print("评估完成！所有结果已保存到:", output_path)
    print("=" * 60)


def create_nature_boxplot(ci_data, output_path):
    """创建Nature期刊风格的箱型图"""
    # 设置Nature风格参数
    plt.rcParams.update({
        'font.size': 7,  # 正文小字体
        'axes.linewidth': 0.5,  # 轴线宽度0.25-1pt
        'axes.labelsize': 7,
        'axes.titlesize': 8,
        'xtick.labelsize': 6,
        'ytick.labelsize': 6,
        'legend.fontsize': 6,
        'figure.titlesize': 8,
        'lines.linewidth': 0.5,
        'patch.linewidth': 0.5,
        'grid.linewidth': 0.25,
        'boxplot.boxprops.linewidth': 0.5,
        'boxplot.whiskerprops.linewidth': 0.5,
        'boxplot.capprops.linewidth': 0.5,
        'boxplot.medianprops.linewidth': 0.8,
        'boxplot.medianprops.color': 'black'
    })

    # 准备绘图数据
    metrics = list(ci_data.keys())
    n_metrics = len(metrics)

    # 创建子图网格
    fig, axes = plt.subplots(n_metrics, 1,
                             figsize=(7, 2 * n_metrics),  # 单栏宽度89mm，高度自适应
                             squeeze=False,
                             dpi=300)  # 印刷质量

    fig.subplots_adjust(hspace=0.8, top=0.92, bottom=0.08, left=0.15, right=0.95)

    # 颜色方案：Nature风格的单色+强调色
    colors = ['#E0E0E0'] * (len(METHODS) - 1) + ['#E31E28']  # 灰色系+红色强调

    # 为每个指标绘制箱型图
    for idx, metric in enumerate(metrics):
        ax = axes[idx, 0]

        # 提取数据
        plot_data = []
        method_labels = []
        means = []

        for method in METHODS:
            scores = ci_data[metric][method]['all_scores']
            clean_scores = [s for s in scores if not np.isnan(s)]
            plot_data.append(clean_scores)
            method_labels.append(method)
            means.append(np.mean(clean_scores) if clean_scores else np.nan)

        # 绘制箱型图
        bp = ax.boxplot(plot_data,
                        labels=method_labels,
                        patch_artist=True,
                        boxprops=dict(facecolor='lightgray', alpha=0.7),
                        medianprops=dict(color='black', linewidth=1.2),
                        whiskerprops=dict(linewidth=0.6),
                        capprops=dict(linewidth=0.6),
                        flierprops=dict(marker='o',
                                        markerfacecolor='white',
                                        markeredgecolor='black',
                                        markersize=3,
                                        markeredgewidth=0.5))

        # 为每个箱子设置颜色
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # 添加均值标记
        for i, mean_val in enumerate(means):
            if not np.isnan(mean_val):
                ax.plot(i + 1, mean_val, marker='D', color='blue',
                        markersize=3, markerfacecolor='white',
                        markeredgecolor='blue', markeredgewidth=0.6)

        # 设置标题和标签
        ax.set_title(metric, fontsize=8, fontweight='bold', pad=8)
        ax.set_ylabel('Score', fontsize=7)

        # 添加网格线（Nature风格：仅水平线）
        ax.yaxis.grid(True, linestyle='--', linewidth=0.25, alpha=0.7, color='gray')
        ax.set_axisbelow(True)

        # 调整坐标轴
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.5)
        ax.spines['bottom'].set_linewidth(0.5)

        # 旋转x轴标签
        ax.tick_params(axis='x', rotation=45, length=2, width=0.5)
        ax.tick_params(axis='y', length=2, width=0.5)

    # 添加总标题
    fig.suptitle('Imputation Method Performance Comparison\n(5-fold cross-validation)',
                 fontsize=9, fontweight='bold', y=0.995)

    # 保存图像
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300,
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  - 箱型图已保存: {output_path}")


# ==================== 启动脚本 ====================
if __name__ == "__main__":
    # 检查必要参数
    if TARGET_COLUMN == "your_target_column":
        print("⚠️  警告: 请修改 TARGET_COLUMN 为您的实际标签列名称！")
        print("   例如: TARGET_COLUMN = 'label'")
    else:
        main()