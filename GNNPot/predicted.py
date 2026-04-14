import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import create_dataset
from STSGNet import Model as model



device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

class Configs:
    def __init__(self, seq_len, pred_len, d_model):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.top_k = 3
        self.e_layers = 2
        self.enc_in = d_model
        self.embed = None
        self.freq = 'h'
        self.individual = False

model=model(configs=Configs(slide_win, pred_len, d_model)).to(device)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from pathlib import Path
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 19,
    "axes.titlesize": 19,
    "axes.labelsize": 19,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 20,
    "lines.linewidth": 1.2
})


FIG_W, FIG_H = 16, 4.8

sensors_name = normal_data.columns[1:51].tolist()
plt_sensors = sensors_name[0:10]

s = []
for i in range(len(plt_sensors)):
    sensor_index = sensors_name.index(plt_sensors[i])
    s.append(sensor_index)
sensors = s
with torch.no_grad():
    one_batch_x, one_batch_y = next(iter(val_dataloader))
    
    one_batch_x = one_batch_x.to(device)
    one_batch_y = one_batch_y.to(device)
    

    outputs = model(one_batch_x, None)
    outputs = outputs[0, :, :]
    batch_y = one_batch_y[0, :, :]


TRUE_COLOR = "#1f77b4"
PRED_COLOR = "#ff7f0e"
LW_TRUE = 1.2
LW_PRED = 1.2
ALPHA = 0.95
TICK_FONTSIZE = 18
LABEL_FONTSIZE = 19
TITLE_FONTSIZE = 19
LEGEND_FONTSIZE = 20
XTICKS = [0, 25, 50, 75, 100]


def force_four_yticks(ax):
    ymin, ymax = ax.get_ylim()
    if np.isclose(ymin, ymax):
        delta = 1e-3 if abs(ymin) < 1 else 0.01 * abs(ymin)
        ymin -= delta
        ymax += delta
        ax.set_ylim(ymin, ymax)
    span = ymax - ymin
    decimals = 3 if span < 0.2 else 2

    ticks_raw = np.linspace(ymin, ymax, 4)
    ticks = np.round(ticks_raw, decimals)

    while len(np.unique(ticks)) < 4 and decimals < 5:
        decimals += 1
        ticks = np.round(ticks_raw, decimals)

    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(f"%.{decimals}f"))


fig, axes = plt.subplots(2, 5, figsize=(FIG_W, FIG_H), constrained_layout=False)
axes = axes.flatten()

for i in range(len(sensors)):
    ax = axes[i]

    ax.plot(batch_y[:, sensors[i]].detach().cpu().numpy().flatten(),
            label="True", color=TRUE_COLOR, linewidth=LW_TRUE, alpha=ALPHA)
    ax.plot(outputs[:, sensors[i]].detach().cpu().numpy().flatten(),
            label="Predicted", color=PRED_COLOR, linewidth=LW_PRED, alpha=ALPHA)

    ax.set_title(f"{plt_sensors[i]}", pad=4, fontsize=TITLE_FONTSIZE)

    if i >= 5:
        ax.set_xlabel("Time Steps", fontsize=LABEL_FONTSIZE)
    if i % 5 == 0:
        ax.set_ylabel("Value", fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.set_xticks(XTICKS)
    ax.set_xlim(0, 100)
    force_four_yticks(ax)
    ax.grid(True, alpha=0.35)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    ncol=2,
    frameon=False,
    columnspacing=1.2,
    handlelength=1.8,
    fontsize=LEGEND_FONTSIZE
)

fig.subplots_adjust(
    left=0.07,
    right=0.995,
    bottom=0.12,
    top=0.80,
    wspace=0.42,
    hspace=0.52
)

plt.show()


