import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# 设置中文黑体
plt.rcParams['font.family'] = ['SimHei']
# 设置英文Times New Roman
plt.rcParams['font.serif'] = ['Times New Roman']

def objective(x, b, c, y, a):
    return np.dot(a, y) + np.dot(b, x) + np.dot(c, x ** 2)

def constraint_eq(x, P_demand):
    return np.sum(x) - P_demand

def admm_solver(P_min, P_max, P_demand, b, c, a, quantum_bits, rho=1.0, max_iter=100, tolerance=1e-6):
    n = len(P_max)
    x = np.zeros(n)  # 初始化发电输出
    z = np.zeros(n)  # 初始化对偶变量
    u = np.zeros(n)  # 初始化缩放对偶变量
    y = np.array([int(bit) for bit in quantum_bits])  # 初始化启动状态

    # 根据量子比特更新P_min和P_max
    for i in range(n):
        if quantum_bits[i] == '0':
            P_min[i] = 0
            P_max[i] = 0

    for _ in range(max_iter):
        # 第一步：最小化目标函数
        objective_fun = lambda x: objective(x, b, c, y, a) + 0.5 * rho * np.linalg.norm(x - z + u) ** 2
        constraints = [{'type': 'eq', 'fun': lambda x: constraint_eq(x, P_demand)}]
        bounds = [(P_min[i], P_max[i]) for i in range(n)]
        result = minimize(objective_fun, x, constraints=constraints, bounds=bounds)
        x = result.x

        # 第二步：更新对偶变量
        z_old = z.copy()
        z = np.maximum(P_min, np.minimum(P_max, x + u))

        # 第三步：更新缩放对偶变量
        u += x - z

        # 检查收敛性
        r_norm = np.linalg.norm(x - z)
        s_norm = np.linalg.norm(-rho * (z - z_old))
        if r_norm < tolerance and s_norm < tolerance:
            break

    total_cost = objective(x, b, c, y, a)
    return x, total_cost

def find_best_solution(P_min, P_max, P_demand, b, c, a, quantum_bits_list):
    results = []
    for quantum_bits in quantum_bits_list:
        solution, total_cost = admm_solver(P_min.copy(), P_max.copy(), P_demand, b, c, a, quantum_bits)
        results.append((quantum_bits, total_cost, solution))

    # 找到最佳解决方案
    best_solution = min(results, key=lambda x: x[1])
    return best_solution, results

def plot_solution(generator_indices, power_outputs, iteration):
    plt.figure(figsize=(10, 10))
    bars = plt.bar(generator_indices, power_outputs, color='tab:blue')
    plt.ylabel('功率P(w)', fontsize=18)
    plt.title(f'时间： {iteration}', fontsize=18)
    plt.xticks(generator_indices)  # 设置x轴刻度为发电机索引
    plt.tick_params(axis='x', labelsize=18)
    plt.tick_params(axis='y', labelsize=18)
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.1f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3点垂直偏移
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=18)
    plt.savefig(f'4机组第{iteration}小时.png')
    plt.show()

# 示例用法
if __name__ == "__main__":
    # 参数
    P_max = np.array([540, 120, 230, 270, 380, 350])  # 发电机的最大功率输出
    P_min = np.array([180, 20, 40, 50, 90, 70])  # 发电机的最小功率输出
    b = np.array([1.8, 0.2, 0.4, 0.5, 0.9, 0.7])  # 发电机的线性成本系数
    c = np.array([0.18, 0.02, 0.04, 0.05, 0.09, 0.07])  # 发电机的二次成本系数
    a = np.array([18, 2, 4, 5, 9, 7])  # 发电机的启动成本系数
    P_demand = 400  # 总功率需求

    # 指示每个发电机状态的量子比特字符串列表
    quantum_bits_list = ['011011', '000011', '000111', '011101', '010011', '010111', '001011']

    # 记录每次迭代的P_demand
    P_demand_history = []

    # 记录每次迭代的最大功率之和和差值
    max_power_sum_history = []
    power_difference_history = []

    # 运行24次迭代，并随机调整参数
    for iteration in range(24):
        # 随机调整P_min和P_max，并有更高的调整率
        adjustment_rate = 0.5
        P_min_adj = P_min * (1 + np.random.uniform(-adjustment_rate, adjustment_rate, size=P_min.shape))
        P_max_adj = P_max * (1 + np.random.uniform(-adjustment_rate, adjustment_rate, size=P_max.shape))

        # 根据不同时间段调整P_demand，并有更平滑的过渡
        if 0 <= iteration < 4:
            P_demand *= 1 + np.random.uniform(-0.75, 0)  # 夜间：低且稳定
        if 4 <= iteration < 8:
            P_demand *= 1 + np.random.uniform(-0.25, 0)
        elif 8 <= iteration < 13:
            P_demand *= 1 + np.random.uniform(0.5, 1)  # 早晨：增加
        elif 13 <= iteration < 18:
            P_demand *= 1 + np.random.uniform(-0.1, 0)  # 下午：略微减少
        elif 18 <= iteration < 20:
            P_demand *= 1 + np.random.uniform(0.1, 0.15)  # 傍晚：增加
        elif 20 <= iteration < 22:
            P_demand *= 1 + np.random.uniform(-0.3, 0)  # 夜间：高且稳定
        else:
            P_demand *= 1 + np.random.uniform(-0.3, 0)

        # 记录调整后的P_demand
        P_demand_history.append(P_demand)

        # 找到调整后参数的最佳解决方案
        best_solution, all_results = find_best_solution(P_min_adj, P_max_adj, P_demand, b, c, a, quantum_bits_list)
        with open("666.txt", 'a', encoding="utf-8") as f:
            for i in best_solution[2]:
                f.write(str(i) + '\n')
            f.write("-------------------------\n")
        # 计算最大功率之和和差值
        max_power_sum = np.sum(P_max_adj)
        power_difference = max_power_sum - P_demand

        # 记录最大功率之和和差值
        max_power_sum_history.append(max_power_sum)
        power_difference_history.append(power_difference)

        # 输出迭代结果
        print(f"迭代 {iteration + 1}")
        print("P_demand:", P_demand)
        print("最大功率之和:", max_power_sum)
        print("差值:", power_difference)
        print("最佳量子比特:", best_solution[0])
        print("最优功率输出:", best_solution[2])
        print("总成本:", best_solution[1])

        # 绘制最佳解决方案的最优功率输出
        optimal_power_outputs = best_solution[2]
        generator_indices = np.arange(len(optimal_power_outputs)) + 1
        plot_solution(generator_indices, optimal_power_outputs, iteration + 1)

    # 绘制P_demand历史变化
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, 25), P_demand_history, marker='o', linestyle='-', color='b')
    plt.xlabel('时间/h', fontsize=18)
    plt.ylabel('功率/MW', fontsize=18)
    plt.title('24小时需求量变化趋势', fontsize=18)
    plt.yticks(ticks=range(160, 450, 20))  # 设置y轴刻度为每4小时
    plt.xticks(ticks=range(0, 25, 4))  # 设置x轴刻度为每4小时
    plt.tick_params(axis='x', labelsize=18)
    plt.tick_params(axis='y', labelsize=18)
    plt.grid(True)
    plt.savefig('需求量变化趋势.png')
    plt.show()
