import dimod
from bqs import pQAOA, COBYLA, QAOA
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
def analyze_samples(samples, units, units_costs_a, units_costs_b, units_costs_c, min_power, ground_energy, max_energy, bqm):
    """
    分析采样结果并计算质量指标
    :param samples: 采样结果
    :param units: 机组列表
    :param units_costs: 机组成本字典
    :param min_power: 最小要求功率
    :param ground_energy: 理论最优解的能量
    :param bqm: 二元二次模型
    :return: 分析结果字典
    """
    solution = {
        'bitstring': None,
        'power': -np.inf,
        'cost': 0,
        'count': 0,
        'energy': np.inf
    }

    # 统计指标
    total_valid = 0
    total_samples = len(samples)
    total_energy = 0.0
    valid_counts = defaultdict(int)
    total_counts = defaultdict(int)

    for sample in samples:
        # 解析样本
        bitstr = ''.join(str(sample.get(f'x{i}', 0)) for i in range(len(units)))
        total_counts[bitstr] += 1

        # 构建赋值字典
        assignment = {f'x{i}': int(bit) for i, bit in enumerate(bitstr)}

        # 计算能量
        energy = bqm.energy(assignment)
        total_energy += energy

        # 计算成本和功率
        cost = sum(units_costs_a[units[i]] * units_powers[units[i]]
                   + units_costs_b[units[i]] * units_powers[units[i]] ** 2
                   + units_costs_c[units[i]]
                   for i, bit in enumerate(bitstr) if bit == '1')
        power = sum(units_powers[units[i]] for i, bit in enumerate(bitstr) if bit == '1')
        valid = (power >= min_power)

        # 统计有效解
        if valid:
            total_valid += 1
            valid_counts[bitstr] += 1
            # 更新最优解 - 最高次数
            if valid_counts[bitstr] > solution['count']:
                solution.update({
                    'bitstring': bitstr,
                    'power': power,
                    'cost': cost,
                    'count': valid_counts[bitstr],
                    'energy': energy
                })
    # 计算质量指标
    valid_ratio = total_valid / total_samples if total_samples else 0

    # 计算平均能量（所有解的平均值）
    avg_energy = total_energy / total_samples if total_samples else 0

    # 计算近似比（所有解的平均能量与理论最优能量之比）
    approx_ratio = 1 - ((avg_energy - ground_energy) / (max_energy - ground_energy)) if (max_energy - ground_energy) != 0 else 0

    return {
        'total_counts': total_counts,
        'valid_counts': valid_counts,
        'valid_ratio': valid_ratio,
        'total_energy': total_energy,
        'avg_energy': avg_energy,
        'approx_ratio': approx_ratio,
        'best_solution': solution
    }


# ===== 1. 参数设置 =====
units_powers = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
units_costs_a = {"1": 1.8, "2": 0.2, "3": 0.4, "4": 0.5, "5": 0.9, "6": 0.7}
units_costs_b = {"1": 0.18, "2": 0.02, "3": 0.04, "4": 0.05, "5": 0.09, "6": 0.07}
units_costs_c = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
minimum_power = 16
units = list(units_costs_a.keys())
n = len(units)

# 计算理论最优解
print("计算理论最优解...")
best_cost = np.inf
all_valid_solutions = []
all_solutions = []
for i in range(2 ** n):
    bitstr = format(i, f'0{n}b')
    cost = sum(units_costs_a[units[j]] * units_powers[units[j]]
               + units_costs_b[units[j]] * units_powers[units[j]] ** 2
               + units_costs_c[units[j]]
               for j, bit in enumerate(bitstr) if bit == '1')
    power = sum(units_powers[units[j]] for j, bit in enumerate(bitstr) if bit == '1')
    all_solutions.append((bitstr, cost, power))
    if power >= minimum_power:
        all_valid_solutions.append((bitstr, cost, power))
        if cost < best_cost:
            best_cost = cost
            best_solution_bitstr = bitstr

if best_cost == np.inf:
    print("警告：无可行解！")
    best_cost = 1  # 避免除0错误
else:
    print(f"理论最低成本: {best_cost}, 比特串: {best_solution_bitstr}")

# 设置惩罚系数
Lambda = 15

print(f"功率约束惩罚系数: {Lambda}")

# ===== 2. 构建QUBO模型 =====
bqm = dimod.BinaryQuadraticModel('BINARY')

# 目标函数：最小化成本
for i, unit in enumerate(units):
    bqm.add_variable(f'x{i}', (units_costs_a[unit] * units_powers[unit]
                     + units_costs_b[unit] * units_powers[unit] ** 2))
    bqm.offset += units_costs_c[unit]
# 功率约束：(minimum_power - 总功率)²
# 二次项部分
for i in range(n):
    for j in range(i, n):
        coeff = units_powers[units[i]] * units_powers[units[j]]
        if i == j:
            bqm.add_variable(f'x{i}', Lambda * coeff)
        else:
            bqm.add_interaction(f'x{i}', f'x{j}', 2 * Lambda * coeff)

# 线性项部分
for i in range(n):
    bqm.add_variable(f'x{i}', -2 * Lambda * minimum_power * units_powers[units[i]])

# 常数项
bqm.offset += Lambda * minimum_power ** 2

print(f"bqm展开为：{bqm}")

obj_max = -np.inf
bit = None
for i in all_solutions:
    assignment = {f'x{j}': int(bit) for j, bit in enumerate(i[0])}
    if bqm.energy(assignment) > obj_max:
        obj_max = bqm.energy(assignment)
        bit = i[0]
print(f"能量最大为：{obj_max}，此时比特串为：{bit}")
# assignment = {f'x{j}': int(bit) for j, bit in enumerate('0000')}
# print(bqm.energy(assignment))

# 计算理论最优解的能量
ground_assignment = {f'x{i}': int(bit) for i, bit in enumerate(best_solution_bitstr)}
ground_energy = bqm.energy(ground_assignment)
print(f"理论最优解能量: {ground_energy:.4f}")

# ===== 3. 问题分解 =====
groupss = [[(0, ), (1, 2, 3, 4, 5)], [(0, 2, 3), (1, 4, 5)]]
for groups in groupss:
    sub_models = []
    for group_indices in groups:
        sub_bqm = dimod.BinaryQuadraticModel('BINARY')
        for i in group_indices:
            sub_bqm.add_variable(f'x{i}', bqm.get_linear(f'x{i}'))
            for j in group_indices:
                if i < j:
                    if (f'x{i}', f'x{j}') in bqm.quadratic:
                        q = bqm.quadratic[(f'x{i}', f'x{j}')]
                        sub_bqm.add_interaction(f'x{i}', f'x{j}', q)
                    elif (f'x{j}', f'x{i}') in bqm.quadratic:
                        q = bqm.quadratic[(f'x{j}', f'x{i}')]
                        sub_bqm.add_interaction(f'x{i}', f'x{j}', q)
        sub_bqm.offset += (bqm.offset / len(groups))
        sub_models.append(sub_bqm)

    print(f"创建了 {len(sub_models)} 个子模型")
    for __ in range(20):
        # ===== 4. 配置并运行pQAOA =====
        p = 2
        pqaoa = pQAOA(model=bqm, models=sub_models, p=p, hyperparameters=None)
        pqaoa.set_optimizer(COBYLA)

        # 跟踪迭代指标
        metrics_history = []
        global_best_energy = np.inf  # 全局最优解能量
        Ratios = []
        eps = 1e-2
        Last_ratio = 0
        Shot = 0
        itera = 0
        while Shot < 10 and itera < 200:
            print(f"\n=== 迭代第{itera + 1}次 ===")

            # 运行优化
            results = pqaoa.optimize(num_iterations=100, num_samples_training=200)
            # 采样并分析
            samples = pqaoa.circuit.sample(num_samples=100, original_basis=True)
            metrics = analyze_samples(samples, units, units_costs_a, units_costs_b, units_costs_c, minimum_power, ground_energy, obj_max, bqm)
            metrics_history.append(metrics)

            # 更新全局最优能量
            if metrics['best_solution']['bitstring'] and metrics['best_solution']['energy'] < global_best_energy:
                global_best_energy = metrics['best_solution']['energy']
                global_best_solution = metrics['best_solution']

            # 输出当前指标
            print(f"有效解比例: {metrics['valid_ratio']:.2%}")
            print(f"平均能量: {metrics['avg_energy']:.4f}")
            print(f"近似比: {metrics['approx_ratio']:.4f}")
            if abs(metrics['approx_ratio'] - Last_ratio) <= eps:
                Shot += 1
            else:
                Shot = 0
            itera += 1
            Last_ratio = metrics['approx_ratio']
            Ratios.append(metrics['approx_ratio'])

            if metrics['best_solution']['bitstring']:
                sol = metrics['best_solution']
                print(f"当前最优解: {sol['bitstring']} (功率={sol['power']}, 能量={sol['energy']:.4f})")
            # 输出全局最优
            if 'global_best_solution' in locals():
                print(f"全局最优解: {global_best_solution['bitstring']} (能量={global_best_energy:.4f})")
        with open("Approx_ratio.txt", "a", encoding="utf-8") as f:
            f.write(f"{Ratios[-1]}\n")

        # ===== 5. 最终采样并分析 =====
        print("\n进行最终采样...")
        # final_samples = pqaoa.circuit.sample(num_samples=100, original_basis=True, parallel=True)
        final_samples = pqaoa.circuit.sample(num_samples=100, original_basis=True)
        final_metrics = analyze_samples(final_samples, units, units_costs_a, units_costs_b, units_costs_c, minimum_power, ground_energy, obj_max, bqm)

        # 更新全局最优解（从最终采样）
        if final_metrics['best_solution']['bitstring'] and final_metrics['best_solution']['energy'] < global_best_energy:
            global_best_energy = final_metrics['best_solution']['energy']
            global_best_solution = final_metrics['best_solution']

        print("\n===== 最终结果 =====")
        print(f"有效解比例: {final_metrics['valid_ratio']:.2%}")
        print(f"平均能量: {final_metrics['avg_energy']:.4f}")
        print(f"近似比: {final_metrics['approx_ratio']:.4f}")
        print(f"理论最优能量: {ground_energy:.4f}")

        if 'global_best_solution' in locals():
            sol = global_best_solution
            print(f"\n全局最优解: {sol['bitstring']} (功率={sol['power']}, 成本={sol['cost']}, 能量={sol['energy']:.4f})")
            print(f"理论最优解: {best_solution_bitstr} (成本={best_cost}, 能量={ground_energy:.4f})")

            # 计算最优解质量
            quality_ratio = sol['power'] / best_cost
            print(f"最优解质量: {quality_ratio:.4f}")

            # ===== 6. 结果可视化 =====
            plt.figure(figsize=(15, 10))

            # 1. 近似比演化（所有解的平均能量/理论最优能量）
            plt.subplot(2, 2, 1)
            approx_ratios = [m['approx_ratio'] for m in metrics_history]
            plt.plot(range(1, itera+1), approx_ratios, 'o-', label='近似比')
            plt.axhline(y=1, color='r', linestyle='--', label='理论最优')
            plt.xlabel('迭代次数')
            plt.ylabel('近似比')
            plt.title('近似比演化 (所有解的平均能量/理论最优能量)')
            plt.legend()
            plt.grid(True)

            # 2. 平均能量演化
            plt.subplot(2, 2, 2)
            avg_energies = [m['avg_energy'] for m in metrics_history]
            plt.plot(range(1, itera+1), avg_energies, 's-', color='purple', label='平均能量')
            plt.axhline(y=ground_energy, color='r', linestyle='--', label='理论最优能量')
            plt.xlabel('迭代次数')
            plt.ylabel('能量')
            plt.title('平均能量演化')
            plt.legend()
            plt.grid(True)

            # 3. 有效解比例演化
            plt.subplot(2, 2, 3)
            valid_ratios = [m['valid_ratio'] for m in metrics_history]
            plt.plot(range(1, itera+1), valid_ratios, 'd-', color='green')
            plt.xlabel('迭代次数')
            plt.ylabel('有效解比例')
            plt.title('有效解比例演化')
            plt.ylim(0, 1)
            plt.grid(True)

            # 4. 最优解能量演化
            plt.subplot(2, 2, 4)
            best_energies = [m['best_solution']['energy'] if m['best_solution']['bitstring'] else np.nan for m in
                             metrics_history]
            plt.plot(range(1, itera+1), best_energies, '^-', color='blue', label='最优解能量')
            plt.axhline(y=ground_energy, color='r', linestyle='--', label='理论最优能量')
            plt.xlabel('迭代次数')
            plt.ylabel('能量')
            plt.title('最优解能量演化')
            plt.legend()
            plt.grid(True)

            plt.tight_layout()
            plt.savefig(f"{__ + 1}", dpi=600)
            plt.show()
        else:
            print("未找到有效解")

        # ===== 7. 问题验证 =====
        print("\n===== 问题验证 =====")
        print(f"机组功率: {units_powers}")
        print(f"机组线性项成本系数: {units_costs_a}")
        print(f"机组二次项成本系数: {units_costs_b}")
        print(f"机组常数项成本系数: {units_costs_c}")
        print(f"最小要求功率: {minimum_power}")

        if all_valid_solutions:
            all_valid_solutions.sort(key=lambda x: x[1])
            print("\n所有有效解:")
            for sol in all_valid_solutions:
                assignment = {f'x{i}': int(bit) for i, bit in enumerate(sol[0])}
                energy = bqm.energy(assignment)
                print(f"{sol[0]}: 功率={sol[1]}, 成本={sol[2]}, 能量={energy:.4f}")

            best_solution = all_valid_solutions[0]
            print(
                f"\n理论最优解: {best_solution[0]} (功率={best_solution[1]}, 成本={best_solution[2]}, 能量={ground_energy:.4f})")

            if 'global_best_solution' in locals():
                qaoa_power = global_best_solution['power']
                ratio = qaoa_power / best_solution[1] if best_solution[1] != 0 else 1
                print(f"QAOA解达到理论最优解的 {ratio:.2%}")
            else:
                print("QAOA未找到有效解")
        else:
            print("无有效解存在")