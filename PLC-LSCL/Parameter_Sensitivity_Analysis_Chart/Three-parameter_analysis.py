import matplotlib.pyplot as plt
import numpy as np

# =========================
# Academic style
# =========================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'legend.fontsize': 8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
    'grid.linestyle': '--',
    'grid.alpha': 0.4
})

colors = {
    'AUC': '#2E86AB',
    'Precision': '#A23B72',
    'Recall': '#F18F01',
    'F1': '#3C7A89'
}

# 前两个子图的纵坐标范围
y_min, y_max = 0.84, 1.04
y_ticks = [0.85, 0.90, 0.95, 1.00]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)

# =====================================================
# (a) Window Length L — Bar
# =====================================================
ax = axes[0]

L_vals = [10, 20, 30, 60]
metrics_L = {
    'AUC': [0.9941, 0.9930, 0.9915, 0.9867],
    'Precision': [0.9004, 0.9056, 0.9221, 0.8767],
    'Recall': [0.9809, 0.9671, 0.9564, 0.9181],
    'F1': [0.9365, 0.9340, 0.9385, 0.8962]
}

x = np.arange(len(L_vals))
width = 0.18
for i, (m, v) in enumerate(metrics_L.items()):
    ax.bar(x + (i - 1.5) * width, v, width,
           color=colors[m], edgecolor='black',
           linewidth=0.4, label=m)

ax.scatter(2, 0.9385, marker='*', s=80, color='black', zorder=5)
ax.annotate('Best $L=30$', xy=(2, 0.9385),
            xytext=(2.2, 0.994),
            arrowprops=dict(arrowstyle='->', lw=0.8),
            ha='center', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in L_vals])
ax.set_xlabel('Window Length $L$')
ax.set_ylabel('Score')
ax.set_ylim(y_min, y_max)
ax.set_yticks(y_ticks)
ax.text(0.5, -0.25, '(a) Window Length Sensitivity',
        transform=ax.transAxes, ha='center', fontsize=11)
ax.legend(loc='upper center', ncol=2, frameon=False)

# =====================================================
# (b) Consistency Weight λ — Dashed line
# =====================================================
ax = axes[1]

lambda_vals = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
metrics_lambda = {
    'AUC': [0.9952, 0.9934, 0.9917, 0.9921, 0.9907, 0.9897, 0.9890, 0.9886, 0.9877, 0.9870, 0.9868],
    'Precision': [0.9239, 0.9245, 0.9209, 0.9228, 0.9072, 0.9039, 0.9018, 0.9002, 0.8967, 0.8872, 0.8801],
    'Recall': [0.9537, 0.9531, 0.9543, 0.9574, 0.9547, 0.9579, 0.9572, 0.9586, 0.9513, 0.9482, 0.9441],
    'F1': [0.9386, 0.9383, 0.9369, 0.9394, 0.9295, 0.9290, 0.9278, 0.9272, 0.9212, 0.9134, 0.9093]
}

for m, v in metrics_lambda.items():
    ax.plot(lambda_vals, v, linestyle='--', marker='o',
            lw=1.5, color=colors[m], label=m)

ax.scatter(0.30, 0.9394, marker='*', s=80, color='black', zorder=5)
ax.annotate('Best $\\lambda=0.30$', xy=(0.30, 0.9394),
            xytext=(0.55, 0.97),
            arrowprops=dict(arrowstyle='->', lw=0.8),
            ha='center', fontsize=8)

ax.set_xticks(lambda_vals)
ax.set_xticklabels([f'{v:.1f}' for v in lambda_vals])
ax.set_xlabel('Consistency Weight $\\lambda$')
ax.set_ylim(y_min, y_max)
ax.set_yticks(y_ticks)
ax.text(0.5, -0.25, '(b) Consistency Weight Sensitivity',
        transform=ax.transAxes, ha='center', fontsize=11)
ax.legend(loc='upper center', ncol=2, frameon=False)

# =====================================================
# (c) Anomaly Score Weight α — Dashed line
# =====================================================
ax = axes[2]

alpha_vals = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
metrics_alpha = {
    'AUC': [0.9960, 0.9960, 0.9960, 0.9960, 0.9960, 0.9960, 0.9960, 0.9959, 0.9959, 0.9954, 0.5703],
    'Precision': [0.9331, 0.9332, 0.9331, 0.9331, 0.9329, 0.9326, 0.9322, 0.9334, 0.9356, 0.9361, 0.7783],
    'Recall': [0.9700, 0.9701, 0.9701, 0.9701, 0.9702, 0.9703, 0.9705, 0.9693, 0.9659, 0.9633, 0.5951],
    'F1': [0.9507, 0.9508, 0.9508, 0.9508, 0.9507, 0.9506, 0.9505, 0.9506, 0.9502, 0.9493, 0.6374]
}

for m, v in metrics_alpha.items():
    ax.plot(alpha_vals, v, linestyle='--', marker='o',
            lw=1.5, color=colors[m], label=m)

ax.scatter(0.10, 0.9508, marker='*', s=80, color='black', zorder=5)
ax.annotate('Best $\\alpha=0.10$', xy=(0.10, 0.9508),
            xytext=(0.40, 0.88),
            arrowprops=dict(arrowstyle='->', lw=0.8),
            ha='center', fontsize=8)

ax.set_xticks(alpha_vals)
ax.set_xticklabels([f'{v:.1f}' for v in alpha_vals])
ax.set_xlabel('Anomaly Score Weight $\\alpha$')
# 第三个子图保持与前两个相同的样式，只改变纵坐标刻度值
ax.set_ylim(0.52, 1.12)
ax.set_yticks([0.55, 0.70, 0.85, 1.00])
ax.text(0.5, -0.25, '(c) Anomaly Weight Sensitivity',
        transform=ax.transAxes, ha='center', fontsize=11)
ax.legend(loc='upper center', ncol=2, frameon=False)

# =====================================================
# Save
# =====================================================
plt.savefig('parameter_sensitivity_analysis.pdf', bbox_inches='tight', dpi=300)
plt.savefig('parameter_sensitivity_analysis.png', bbox_inches='tight', dpi=300)
# plt.show()