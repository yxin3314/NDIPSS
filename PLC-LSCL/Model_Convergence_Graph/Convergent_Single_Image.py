import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatterMathtext, ScalarFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# ================== 学术字体规范配置（仅此处调整） ==================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],   # 论文常用字体
    'mathtext.fontset': 'cm',            # 数学公式 Computer Modern
    'axes.unicode_minus': False,         # 负号正常显示

    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 10,

    'axes.grid': True,
    'grid.alpha': 0.15,
    'grid.linestyle': '--'
})
# ==================================================================

# 数据加载
epochs = np.arange(1, 41)
recon_loss = [0.037045, 0.004628, 0.002658, 0.001882, 0.001492, 0.001290, 0.001129, 0.000996, 0.000860, 0.000735,
              0.000696, 0.000679, 0.000663, 0.000656, 0.000618, 0.000586, 0.000542, 0.000511, 0.000495, 0.000490,
              0.000487, 0.000492, 0.000479, 0.000478, 0.000471, 0.000476, 0.000463, 0.000459, 0.000463, 0.000465,
              0.000456, 0.000447, 0.000433, 0.000425, 0.000414, 0.000405, 0.000391, 0.000377, 0.000378, 0.000370]
consist_loss = [1.912222, 1.904283, 1.903696, 1.903585, 1.903256, 1.903170, 1.902791, 1.902786, 1.902530, 1.902576,
                1.902337, 1.902419, 1.902372, 1.902101, 1.902268, 1.902201, 1.901903, 1.902070, 1.901961, 1.901983,
                1.902158, 1.901993, 1.902039, 1.901747, 1.901927, 1.901962, 1.901827, 1.901864, 1.901707, 1.901726,
                1.901679, 1.901626, 1.901671, 1.901508, 1.901620, 1.901725, 1.901524, 1.901681, 1.901498, 1.901415]
total_loss = [0.610712, 0.575913, 0.573767, 0.572958, 0.572469, 0.572241, 0.571966, 0.571832, 0.571619, 0.571508,
              0.571397, 0.571405, 0.571375, 0.571286, 0.571298, 0.571247, 0.571113, 0.571132, 0.571083, 0.571085,
              0.571135, 0.571090, 0.571091, 0.571003, 0.571049, 0.571065, 0.571011, 0.571019, 0.570975, 0.570983,
              0.570960, 0.570935, 0.570934, 0.570877, 0.570900, 0.570922, 0.570848, 0.570881, 0.570828, 0.570795]

# 设定画布尺寸 - 压缩高度，保持宽度不变
fig, axes = plt.subplots(3, 1, figsize=(4.5, 6.5))  # 高度从 8.5 压缩到 6.5
plt.subplots_adjust(hspace=0.35)  # 稍微增加子图间距以适应压缩

# --- 子图 1: 重建损失 ---
ax1 = axes[0]
ax1.semilogy(epochs, recon_loss, color='#1f77b4', marker='o', markersize=3, lw=1.2, markevery=2)
ax1.set_title('(a) Reconstruction Loss', loc='left', fontsize=10)
ax1.set_ylabel('Loss Value')
ax1.set_xlim(1, 40)
ax1.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=8))  # 减少刻度数量
ax1.yaxis.set_major_formatter(LogFormatterMathtext())

# 调整子图1的y轴范围，移除顶部空白
ax1.set_ylim(3e-4, 4e-2)

# --- 子图 2: 一致性损失 ---
ax2 = axes[1]
ax2.plot(epochs, consist_loss, color='#d62728', marker='s', markersize=3, lw=1.2, markevery=2)
ax2.set_title('(b) Consistency Loss', loc='left', fontsize=10)
ax2.set_ylabel('Loss Value')
ax2.set_xlim(1, 40)

# 调整子图2的y轴范围，减少空白区域
ax2.set_ylim(1.9012, 1.9125)

ax2.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
ax2.yaxis.set_major_locator(plt.MaxNLocator(5))  # 减少y轴刻度数量

# 调整子图2的插图位置和大小
axins2 = inset_axes(ax2, width="25%", height="45%", loc='lower left',
                   bbox_to_anchor=(0.6, 0.3, 1, 1), bbox_transform=ax2.transAxes)
axins2.plot(epochs, consist_loss, color='#d62728', marker='s', markersize=2, lw=0.8)
axins2.set_xlim(30, 40)
axins2.set_ylim(1.9014, 1.9017)
axins2.set_yticks([1.9014, 1.90155, 1.9017])
axins2.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
mark_inset(ax2, axins2, loc1=2, loc2=4, fc="none", ec="0.5", ls="--", lw=0.5)

# --- 子图 3: 总损失 ---
ax3 = axes[2]
ax3.plot(epochs, total_loss, color='#2ca02c', marker='^', markersize=3, lw=1.2, markevery=2)
ax3.set_title('(c) Total Loss', loc='left', fontsize=10)
ax3.set_ylabel('Loss Value')
ax3.set_xlabel('Training Epoch')
ax3.set_xlim(1, 40)

# 调整子图3的y轴范围，减少空白区域
ax3.set_ylim(0.5707, 0.611)

ax3.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
ax3.yaxis.set_major_locator(plt.MaxNLocator(6))  # 减少y轴刻度数量

# 调整子图3的插图位置和大小
axins3 = inset_axes(ax3, width="25%", height="45%", loc='lower left',
                   bbox_to_anchor=(0.6, 0.3, 1, 1), bbox_transform=ax3.transAxes)
axins3.plot(epochs, total_loss, color='#2ca02c', marker='^', markersize=2, lw=0.8)
axins3.set_xlim(30, 40)
axins3.set_ylim(0.57075, 0.57095)
axins3.set_yticks([0.5708, 0.57085, 0.5709])
axins3.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
mark_inset(ax3, axins3, loc1=2, loc2=4, fc="none", ec="0.5", ls="--", lw=0.5)

# Y轴标签对齐
fig.align_ylabels(axes)

# 进一步压缩垂直间距
plt.subplots_adjust(top=0.97, bottom=0.08, hspace=0.35)

# ================== 同时导出 PDF + PNG ==================
plt.savefig('Final.pdf', bbox_inches='tight', dpi=400)
plt.savefig('Final.png', bbox_inches='tight', dpi=400)
# ======================================================

plt.show()