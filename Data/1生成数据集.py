from pathlib import Path

import pandas as pd

# 读取钓鱼节点编码数据
data_dir = Path(__file__).resolve().parent
df_phishing = pd.read_csv(data_dir / "钓鱼节点编码.csv")
phishing_nodes = set(df_phishing['Encoded_Value'].astype(str))  # 创建钓鱼节点编码的集合用于快速查找

# 要处理的时间片段（单位小时）
time_windows = [24]
num = 50

# 遍历每个时间窗口的数据文件
for hour in time_windows:
    # 构造路径和文件名
    input_path = data_dir / f"{hour}h" / f"{hour}_Other_{num}_timesliced.csv"
    output_path = data_dir / f"{hour}_{num}_Other_merged_output_time.csv"

    # 读取特征数据
    df_features = pd.read_csv(input_path)

    # 根据key是否在钓鱼节点编码中设置label
    df_features['label'] = df_features['key'].astype(str).apply(
        lambda x: 1 if x in phishing_nodes else 0
    )

    # 删除全为空的行
    df_features = df_features.dropna(how='all')

    # 保存结果
    df_features.to_csv(output_path, index=False)
    print(f"✅ Saved: {output_path}")
    print(f"📊 标签统计 - 钓鱼节点(1): {(df_features['label'] == 1).sum()}, 正常节点(0): {(df_features['label'] == 0).sum()}")
