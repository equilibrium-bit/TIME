"""
分析每一折训练集中簇标签与低血压风险的关系
检查哪些折不符合"簇0=低风险，簇1=高风险"的设定
"""
import pandas as pd
import os

# 数据路径
DATA_DIR = r'D:\TIME模型\data\processed_data'

print("=" * 80)
print("Cluster-Risk Relationship Analysis")
print("=" * 80)
print("\nExpected: Cluster 0 = Low Risk, Cluster 1 = High Risk")
print("=" * 80)

results = []

for fold in range(5):
    fold_dir = os.path.join(DATA_DIR, f'fold{fold}')
    train_file = os.path.join(fold_dir, 'train_with_clusters.csv')

    print(f"\n{'=' * 80}")
    print(f"Fold {fold}")
    print('=' * 80)

    # 读取训练集
    df = pd.read_csv(train_file)

    # 统计每个簇的低血压率
    cluster_stats = df.groupby('cluster_label')['hypotension'].agg([
        ('total', 'count'),
        ('positive', 'sum'),
        ('hypotension_rate', 'mean')
    ]).round(4)

    print("\nCluster Statistics:")
    print(cluster_stats)

    # 检查是否符合预期
    if len(cluster_stats) >= 2:
        cluster0_rate = cluster_stats.loc[0, 'hypotension_rate']
        cluster1_rate = cluster_stats.loc[1, 'hypotension_rate']

        print(f"\nCluster 0 hypotension rate: {cluster0_rate:.2%}")
        print(f"Cluster 1 hypotension rate: {cluster1_rate:.2%}")

        # 判断是否符合预期（簇0应该是低风险，簇1应该是高风险）
        is_correct = cluster0_rate < cluster1_rate

        if is_correct:
            print("[OK] CORRECT: Cluster 0 (low risk) < Cluster 1 (high risk)")
            status = "CORRECT"
        else:
            print("[X] INCORRECT: Cluster 0 (low risk) > Cluster 1 (high risk)")
            print("  -> Need to swap cluster labels!")
            status = "INCORRECT - NEED SWAP"

        results.append({
            'Fold': fold,
            'Cluster_0_Rate': f"{cluster0_rate:.2%}",
            'Cluster_1_Rate': f"{cluster1_rate:.2%}",
            'Status': status
        })
    else:
        print("Warning: Less than 2 clusters found!")
        results.append({
            'Fold': fold,
            'Cluster_0_Rate': 'N/A',
            'Cluster_1_Rate': 'N/A',
            'Status': 'ERROR'
        })

# 汇总结果
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

results_df = pd.DataFrame(results)
print("\n", results_df.to_string(index=False))

# 统计需要修正的折数
incorrect_folds = [r['Fold'] for r in results if 'INCORRECT' in r['Status']]
if incorrect_folds:
    print(f"\n[!] Folds that need cluster label swapping: {incorrect_folds}")
    print(f"   Total: {len(incorrect_folds)}/5 folds")
else:
    print("\n[OK] All folds are correctly labeled!")

print("=" * 80)
