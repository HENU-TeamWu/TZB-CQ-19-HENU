import random
import math
import numpy as np
import matplotlib.pyplot as plt
import time


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
class ACO_UC(object):
    def __init__(self, units, units_costs_a, units_costs_b, units_costs_c, units_powers, min_power, Lambda):
        self.m = 50  # 蚂蚁数量
        self.alpha = 1  # 信息素重要程度因子
        self.beta = 5  # 启发函数重要因子
        self.rho = 0.1  # 信息素挥发因子
        self.Q = 1  # 常量系数
        self.units = units  # 机组列表
        self.units_costs_a = units_costs_a  # 机组线性成本系数
        self.units_costs_b = units_costs_b  # 机组二次成本系数
        self.units_costs_c = units_costs_c  # 机组常数成本系数
        self.units_powers = units_powers  # 机组功率
        self.min_power = min_power  # 最小要求功率
        self.Lambda = Lambda  # 拉格朗日惩罚系数
        self.num_units = len(units)  # 机组数量
        self.Tau = np.ones([2, self.num_units])  # 信息素矩阵，2表示机组开或关
        self.Table = [[0 for _ in range(self.num_units)] for _ in range(self.m)]  # 生成的蚁群
        self.iter = 1
        self.iter_max = 500
        self.paths = None  # 蚁群中每个个体的成本
        # 存储存储每个温度下的最终路径，画出收敛图
        self.iter_x = []
        self.iter_y = []
        self.approx_ratios = []  # 存储每次迭代的近似比

        # 计算理论最大成本和理论最小成本
        self.min_cost, self.max_cost = self.compute_theoretical_costs()

    def compute_theoretical_costs(self):
        all_costs = []
        n = len(self.units)
        for i in range(2 ** n):
            bitstr = format(i, f'0{n}b')
            solution = [int(bit) for bit in bitstr]
            cost = self.compute_cost(solution)
            all_costs.append(cost)
        return min(all_costs), max(all_costs)

    # 轮盘赌选择
    def rand_choose(self, p):
        x = np.random.rand()
        for i, t in enumerate(p):
            x -= t
            if x <= 0:
                break
        return i

    # 生成蚁群
    def get_ants(self):
        for i in range(self.m):
            for j in range(self.num_units):
                P = [self.Tau[0][j] ** self.alpha, self.Tau[1][j] ** self.alpha]
                P_sum = sum(P)
                P = [x / P_sum for x in P]
                # 轮盘赌选择机组的开或关
                index = self.rand_choose(P)
                self.Table[i][j] = index

    # 计算一个解的成本
    def compute_cost(self, solution):
        cost = sum(self.units_costs_a[self.units[i]] * self.units_powers[self.units[i]] * solution[i]
                   + self.units_costs_b[self.units[i]] * (self.units_powers[self.units[i]] * solution[i]) ** 2
                   + self.units_costs_c[self.units[i]] * solution[i]
                   for i in range(self.num_units))
        power = sum(self.units_powers[self.units[i]] * solution[i] for i in range(self.num_units))
        penalty = self.Lambda * max(0, self.min_power - power) ** 2
        return cost + penalty

    # 计算一个群体的成本
    def compute_paths(self, paths):
        result = []
        for one in paths:
            cost = self.compute_cost(one)
            result.append(cost)
        return result

    # 更新信息素
    def update_Tau(self):
        delta_tau = np.zeros([2, self.num_units])
        paths = self.compute_paths(self.Table)
        for i in range(self.m):
            for j in range(self.num_units):
                if self.Table[i][j] == 0:
                    delta_tau[0][j] = delta_tau[0][j] + self.Q / paths[i]
                else:
                    delta_tau[1][j] = delta_tau[1][j] + self.Q / paths[i]
        self.Tau = (1 - self.rho) * self.Tau + delta_tau

    def aco(self):
        best_cost = math.inf
        best_solution = None
        for cnt in range(self.iter_max):
            # 生成新的蚁群
            self.get_ants()
            self.paths = self.compute_paths(self.Table)
            # 取该蚁群的最优解
            tmp_cost = min(self.paths)
            tmp_solution = self.Table[self.paths.index(tmp_cost)]
            # 更新最优解
            if tmp_cost < best_cost:
                best_cost = tmp_cost
                best_solution = tmp_solution
            # 更新信息素
            self.update_Tau()

            # 计算近似比
            avg_cost = np.mean(self.paths)
            approx_ratio = 1 - ((avg_cost - self.min_cost) / (self.max_cost - self.min_cost))
            self.approx_ratios.append(approx_ratio)

            # 保存结果
            self.iter_x.append(cnt)
            self.iter_y.append(best_cost)
            print(f"迭代次数: {cnt}, 最小成本: {best_cost}, 近似比: {approx_ratio}")
        return best_cost, best_solution, approx_ratio

    def run(self):
        best_cost, best_solution, approx_ratio = self.aco()
        return best_solution, best_cost, approx_ratio

    def plot_approx_ratio(self):
        plt.plot(self.iter_x, self.approx_ratios)
        plt.title('UC问题:蚁群算法近似比演化')
        plt.xlabel('迭代次数')
        plt.ylabel('近似比')
        plt.show()

result = []
for i in range(50):
    start = time.time()
    # 参数设置
    units_powers = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
    units_costs_a = {"1": 1.8, "2": 0.2, "3": 0.4, "4": 0.5, "5": 0.9, "6": 0.7}
    units_costs_b = {"1": 0.18, "2": 0.02, "3": 0.04, "4": 0.05, "5": 0.09, "6": 0.07}
    units_costs_c = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
    minimum_power = 16
    units = list(units_costs_a.keys())
    Lambda = 15

    aco_uc = ACO_UC(units, units_costs_a, units_costs_b, units_costs_c, units_powers, minimum_power, Lambda)
    Best_solution, Best_cost, approx_ratio = aco_uc.run()
    print("最优解:", Best_solution)
    print("最小成本:", Best_cost)
    result.append(approx_ratio)
    # 绘制收敛图
    plt.plot(aco_uc.iter_x, aco_uc.iter_y)
    plt.title('UC问题:蚁群算法规划结果')
    plt.xlabel('迭代次数')
    plt.ylabel('最小成本')
    plt.show()
    end = time.time()
    with open("TTimmm.txt", 'a', encoding='utf-8') as f:
        f.write(str(end - start))
    # 绘制近似比演化图
    aco_uc.plot_approx_ratio()
with open("approx.txt", 'a', encoding="utf-8") as f:
    for i in result:
        f.write(f"{i}\n")
