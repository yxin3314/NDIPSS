import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import os

# 设置专业学术图的样式
plt.style.use('default')
plt.rcParams['figure.figsize'] = [20, 8]
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['font.family'] = 'DejaVu Sans'


def load_and_prepare_data(results_file_path):
    """
    加载并准备异常检测结果数据
    """
    try:
        # 读取结果文件
        df = pd.read_csv(results_file_path)
        print(f"成功加载数据，共 {len(df)} 行")

        # 确保时间戳列存在并转换为datetime格式
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')
        elif df.index.name == 'timestamp':
            df.index = pd.to_datetime(df.index)
        else:
            raise ValueError("未找到时间戳列")

        # 检查必要的列是否存在
        required_columns = ['anomaly_score', 'true_label']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"缺少必要列: {col}")

        print(f"数据时间范围: {df.index.min()} 到 {df.index.max()}")
        return df

    except Exception as e:
        print(f"数据加载错误: {e}")
        return None


def select_time_periods(df, time_periods):
    """
    选择指定的时间段数据
    """
    period_data = {}

    for i, (start, end) in enumerate(time_periods):
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)

        # 选择时间段内的数据
        mask = (df.index >= start_dt) & (df.index <= end_dt)
        period_df = df[mask].copy()

        if len(period_df) > 0:
            # 计算该时间段的最佳阈值
            threshold = calculate_optimal_threshold(
                period_df['anomaly_score'].values,
                period_df['true_label'].values
            )

            period_data[f'period_{i + 1}'] = {
                'data': period_df,
                'start': start_dt,
                'end': end_dt,
                'label': f'{start_dt.strftime("%m-%d %H:%M")} - {end_dt.strftime("%H:%M")}',
                'threshold': threshold
            }
            print(f"时间段 {i + 1}: {len(period_df)} 个样本, 阈值: {threshold:.4f}")
        else:
            print(f"警告: 时间段 {i + 1} 无数据")

    return period_data


def calculate_optimal_threshold(anomaly_scores, true_labels):
    """
    计算基于F1分数的最佳阈值
    """
    from sklearn.metrics import f1_score

    best_threshold = 0
    best_f1 = 0

    # 在异常分数范围内搜索最佳阈值
    thresholds = np.linspace(np.min(anomaly_scores), np.max(anomaly_scores), 1000)

    for threshold in thresholds:
        pred_labels = (anomaly_scores > threshold).astype(int)
        if np.sum(pred_labels) > 0:  # 避免除零
            f1 = f1_score(true_labels, pred_labels)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

    return best_threshold


def find_continuous_periods(mask, time_index):
    """
    找到连续的True值时间段
    """
    periods = []
    in_period = False
    start_time = None

    for i, (is_anomaly, timestamp) in enumerate(zip(mask, time_index)):
        if is_anomaly and not in_period:
            # 开始新的异常时段
            in_period = True
            start_time = timestamp
        elif not is_anomaly and in_period:
            # 结束当前异常时段
            in_period = False
            periods.append((start_time, time_index[i - 1]))
            start_time = None

    # 处理最后一个时段
    if in_period and start_time is not None:
        periods.append((start_time, time_index[-1]))

    return periods


def create_optimized_anomaly_plot(period_data, save_path=None):
    """
    创建优化后的异常检测分析图（图例在底部居中）
    """
    # 创建2x5的子图布局，底部预留图例行
    fig = plt.figure(figsize=(20, 8))

    # 定义网格布局：前两行用于子图，最后一行用于图例（高度比例 10:10:0.5）
    gs = plt.GridSpec(3, 5, height_ratios=[10, 10, 0.5], hspace=0.5, wspace=0.35)

    # 底部图例区域
    legend_ax = plt.subplot(gs[2, :])
    legend_ax.axis('off')

    # 十个子图（2行5列，位于前两行）
    axes = []
    for row in range(2):
        for col in range(5):
            axes.append(plt.subplot(gs[row, col]))

    # 颜色定义（保持不变）
    colors = {
        'anomaly_score': '#1f77b4',
        'threshold': '#d62728',
        'true_anomaly': '#ff7f0e',
        'predicted_anomaly': '#2ca02c'
    }

    # 为每个时间段创建子图（保持不变，仅修改 xlabel）
    for idx, (period_key, period_info) in enumerate(period_data.items()):
        if idx >= 10:
            break

        ax = axes[idx]
        df = period_info['data']
        threshold = period_info['threshold']

        predicted_labels = (df['anomaly_score'] > threshold).astype(int)

        time_delta = (df.index - df.index[0]).total_seconds() / 60
        relative_time = time_delta - time_delta[0]

        ax.plot(relative_time, df['anomaly_score'],
                color=colors['anomaly_score'], linewidth=2,
                label='Anomaly Score', zorder=3)

        ax.axhline(y=threshold, color=colors['threshold'], linestyle='--',
                   linewidth=2, label='Threshold', zorder=4)

        ax.text(relative_time[-1] * 0.98, threshold * 1.02,
                f'Threshold: {threshold:.3f}',
                fontsize=10, ha='right', va='bottom')

        # 真实异常区域
        true_anomaly_mask = df['true_label'] == 1
        if true_anomaly_mask.any():
            true_anomaly_periods = find_continuous_periods(true_anomaly_mask, df.index)
            for start, end in true_anomaly_periods:
                start_idx = df.index.get_loc(start)
                end_idx = df.index.get_loc(end)
                start_rel = relative_time[start_idx]
                end_rel = relative_time[end_idx]
                ax.axvspan(start_rel, end_rel, alpha=0.4, color=colors['true_anomaly'],
                           label='True Anomaly' if start == true_anomaly_periods[0][0] else "")

        # 预测异常区域
        score_array = df['anomaly_score'].values
        pred_anomaly_mask = score_array > threshold
        if pred_anomaly_mask.any():
            pred_anomaly_periods = find_continuous_periods(pred_anomaly_mask, df.index)
            for start, end in pred_anomaly_periods:
                start_idx = df.index.get_loc(start)
                end_idx = df.index.get_loc(end)
                start_rel = relative_time[start_idx]
                end_rel = relative_time[end_idx]
                ax.axvspan(start_rel, end_rel, alpha=0.2, color=colors['predicted_anomaly'],
                           label='Predicted Anomaly' if start == pred_anomaly_periods[0][0] else "")

        ax.set_title(period_info['label'], fontsize=11, pad=10)

        # 【修改点】x轴标签改为 "Time (min)"
        ax.set_xlabel('Time (min)')
        ax.set_ylabel('Anomaly Score')

        ax.tick_params(axis='x', rotation=0)
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_xlim(0, relative_time[-1])

        max_time = relative_time[-1]
        if max_time <= 5:
            step = 1
        elif max_time <= 15:
            step = 2
        else:
            step = 2
        x_ticks = np.arange(0, max_time + step, step)
        ax.set_xticks(x_ticks)

    # 创建统一的图例（放置在底部居中，无边框）
    legend_elements = [
        plt.Line2D([0], [0], color=colors['anomaly_score'], lw=2, label='Anomaly Score'),
        plt.Line2D([0], [0], color=colors['threshold'], linestyle='--', lw=2, label='Threshold'),
        Patch(facecolor=colors['true_anomaly'], alpha=0.4, label='True Anomaly'),
        Patch(facecolor=colors['predicted_anomaly'], alpha=0.2, label='Predicted Anomaly')
    ]

    legend_ax.legend(handles=legend_elements,
                     loc='center',          # 在图例子图内居中
                     ncol=4,
                     frameon=False,
                     fancybox=False,
                     shadow=False,
                     fontsize=12)

    plt.tight_layout()
    # 不再需要额外的 subplots_adjust，因为图例已在底部预留空间

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"分析图已保存至: {save_path}")
        plt.savefig(f'{save_path}.pdf', bbox_inches='tight', facecolor='white')

    plt.show()
    return fig

# 主执行函数
def main():
    """
    主函数：执行异常检测可视化分析
    """
    # 文件路径配置
    RESULTS_FILE = '../detailed_results/detailed_scores.csv'

    # 定义分析的十个时间段（10分钟间隔）
    TIME_PERIODS = [
        ('2022-08-12 21:30:00', '2022-08-12 21:40:00'),
        ('2022-08-12 23:30:00', '2022-08-12 23:40:00'),
        ('2022-08-13 02:20:00', '2022-08-13 02:30:00'),
        ('2022-08-13 04:40:00', '2022-08-13 04:50:00'),
        ('2022-08-17 01:20:00', '2022-08-17 01:30:00'),
        ('2022-08-17 22:40:00', '2022-08-17 22:50:00'),
        ('2022-08-18 13:45:00', '2022-08-18 13:55:00'),
        ('2022-08-18 18:40:00', '2022-08-18 18:50:00'),
        ('2022-08-19 02:40:00', '2022-08-19 02:50:00'),
        ('2022-08-19 14:15:00', '2022-08-19 14:25:00')
    ]

    # 加载数据
    print("Loading anomaly detection results...")
    df = load_and_prepare_data(RESULTS_FILE)

    if df is None:
        print("Failed to load data. Please check the file path.")
        return

    # 选择时间段数据
    print("\nSelecting time periods for analysis...")
    period_data = select_time_periods(df, TIME_PERIODS)

    if not period_data:
        print("No data found for the specified time periods.")
        return

    # 创建优化后的可视化图表
    print("\nCreating optimized anomaly detection analysis plot...")
    fig = create_optimized_anomaly_plot(
        period_data,
        save_path='optimized_anomaly_analysis2.png'
    )

    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    # 确保必要的库已安装
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        print("Please install scikit-learn: pip install scikit-learn")
        exit(1)

    main()