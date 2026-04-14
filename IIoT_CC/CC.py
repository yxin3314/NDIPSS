import numpy as np

# ================= 参数（自行填写） =================
N = ...                   # 仿真次数
PA_list = ...             # 发射功率数组（如 np.linspace(...)）

sigma_b2 = ...            # Bob噪声功率
sigma_w2 = ...            # Willie噪声功率
epsilon = ...             # 隐蔽约束

# ================= 基本函数 =================
def rayleigh_channel(size):
    h = (np.random.randn(size) + 1j*np.random.randn(size)) / np.sqrt(2)
    return np.abs(h) ** 2

def rate(snr):
    return np.log2(1 + snr)

def detection_error(PA, h_aw):
    snr_w = PA * h_aw / sigma_w2
    xi = ...              # 检测误差表达式（自行填写）
    return xi

# ================= 主程序 =================
covert_rates = []

for PA in PA_list:

    # 信道
    h_ab = rayleigh_channel(N)
    h_aw = rayleigh_channel(N)

    # SNR
    snr_ab = PA * h_ab / sigma_b2

    # 速率
    R = rate(snr_ab)

    # Willie检测误差概率
    xi = detection_error(PA, h_aw)

    # 满足隐蔽约束
    valid = xi >= (1 - epsilon)

    # 隐蔽速率
    if np.any(valid):
        Rc = np.mean(R[valid])
    else:
        Rc = 0

    covert_rates.append(Rc)

# ================= 输出 =================
for pa, rc in zip(PA_list, covert_rates):
    print(f"PA={pa}, Rc={rc}")