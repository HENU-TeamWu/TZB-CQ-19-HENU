import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def objective(x, b, c, y, a):
    return np.dot(a, y) + np.dot(b, x) + np.dot(c, x ** 2)
def constraint_eq(x, P_demand):
    return np.sum(x) - P_demand
def admm_solver(P_min, P_max, P_demand, b, c, a, quantum_bits, rho=1.0, max_iter=100, tolerance=1e-6):
    n = len(P_max)
    x = np.zeros(n)  # 初始化x
    z = np.zeros(n)  # 初始化z
    u = np.zeros(n)  # 初始化u
    y = np.array([int(bit) for bit in quantum_bits])  # 将量子比特字符串转为整数数组

    # 设置量子比特为0的发电机的P_min和P_max为0
    for i in range(n):
        if quantum_bits[i] == '0':
            P_min[i] = 0
            P_max[i] = 0

    for _ in range(max_iter):
        # 步骤1：最小化目标函数
        objective_fun = lambda x: objective(x, b, c, y, a) + 0.5 * rho * np.linalg.norm(x - z + u) ** 2
        constraints = [{'type': 'eq', 'fun': lambda x: constraint_eq(x, P_demand)}]
        bounds = [(P_min[i], P_max[i]) for i in range(n)]
        result = minimize(objective_fun, x, constraints=constraints, bounds=bounds)
        x = result.x

        # 步骤2：更新对偶变量
        z_old = z.copy()
        z = np.maximum(P_min, np.minimum(P_max, x + u))

        # 步骤3：更新缩放的对偶变量
        u += x - z

        # 检查收敛
        r_norm = np.linalg.norm(x - z)
        s_norm = np.linalg.norm(-rho * (z - z_old))
        if r_norm < tolerance and s_norm < tolerance:
            break

    total_cost = objective(x, b, c, y, a)
    return x, total_cost


# 找到最佳解决方案
def find_best_solution(P_min, P_max, P_demand, b, c, a, quantum_bits_list):
    results = []
    for quantum_bits in quantum_bits_list:
        solution, total_cost = admm_solver(P_min.copy(), P_max.copy(), P_demand, b, c, a, quantum_bits)
        results.append((quantum_bits, total_cost, solution))

    # 找到最优解决方案
    best_solution = min(results, key=lambda x: x[1])
    return best_solution, results

# 示例用法
if __name__ == "__main__":
    # 参数
    P_max = np.array([540, 120, 230, 270, 380, 350])  # 发电机的最大功率输出
    P_min = np.array([180, 20, 40, 50, 90, 70])  # 发电机的最小功率输出
    b = np.array([1.8, 0.2, 0.4, 0.5, 0.9, 0.7])  # 发电机的线性成本系数
    c = np.array([0.18, 0.02, 0.04, 0.05, 0.09, 0.07])  # 发电机的二次成本系数
    a = np.array([18, 2, 4, 5, 9, 7])  # 发电机的启动成本系数
    P_demand = 400  # 总功率需求

    # 量子比特列表
    quantum_bits_list = ['011011', '011000', '000011', '000111', '011101', '010011', '010111', '001011']

    best_solution, all_results = find_best_solution(P_min, P_max, P_demand, b, c, a, quantum_bits_list)

    print("最佳量子比特:", best_solution[0])
    print("最优功率输出:", best_solution[2])
    print("总成本:", best_solution[1])

    # 设置中文黑体
    plt.rcParams['font.family'] = ['SimHei']
    # 设置英文Times New Roman
    plt.rcParams['font.serif'] = ['Times New Roman']

    optimal_power_outputs = best_solution[2]
    generator_indices = np.arange(len(optimal_power_outputs)) + 1

    plt.figure(figsize=(10, 10))
    bars = plt.bar(generator_indices, optimal_power_outputs, color='tab:blue')
    plt.ylabel('功率P(w)', fontsize=18)
    plt.xticks(generator_indices)  # 设置x轴刻度为每个发电机
    plt.yticks(ticks=range(0, 550, 50))  # 设置y轴刻度
    plt.tick_params(axis='x', labelsize=18)
    plt.tick_params(axis='y', labelsize=18)

    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.1f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 点垂直偏移
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=18)
    plt.text(0.05, 0.95, f'电力需求D(w): {P_demand}', fontsize=18, ha='left', va='top', transform=plt.gca().transAxes)
    plt.show()
