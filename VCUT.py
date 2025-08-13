import numpy as np
from collections import defaultdict
import itertools
import dimod
import networkx as nx
from scipy.linalg import expm
from scipy.linalg import logm
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def build_adjacency_matrix(bqm, n):
    """
    从QUBO模型中构建邻接矩阵
    :param bqm: 二元二次模型
    :param n: 变量数量
    :return: 邻接矩阵 (n x n)
    """
    adj = np.zeros((n, n))
    for (u, v), weight in bqm.quadratic.items():
        i = int(u[1:])  # 提取变量索引（如'x0'->0）
        j = int(v[1:])
        abs_weight = abs(weight)
        adj[i][j] = abs_weight
        adj[j][i] = abs_weight  # 对称矩阵
    return adj


def calculate_total_weight(adj):
    """
    计算图的总权重
    :param adj: 邻接矩阵
    :return: 总权重
    """
    total = 0
    n = adj.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            total += adj[i][j]
    return total


def generate_partitions(n, min_groups=2):
    """
    生成所有可能的非空划分（递归实现）
    :param n: 元素数量
    :param min_groups: 最小分组数
    :return: 所有划分的列表
    """
    elements = list(range(n))
    partitions = []

    def recursive_partition(elems, k):
        if k == 1:
            return [[elems]]
        if len(elems) == 0:
            return []
        if len(elems) == 1:
            return [[elems]]

        result = []
        first = elems[0]
        # 情况1：first单独成组
        for p in recursive_partition(elems[1:], k - 1):
            result.append([[first]] + p)

        # 情况2：first加入已有组
        for p in recursive_partition(elems[1:], k):
            for i in range(len(p)):
                new_p = [group[:] for group in p]
                new_p[i].append(first)
                if len(new_p) < k:
                    continue
                else:
                    result.append(new_p)
        return result

    # 生成min_groups到n组的所有划分
    all_partitions = []
    for k in range(min_groups, n + 1):
        all_partitions.extend(recursive_partition(elements, k))
    return all_partitions


def compute_von_neumann_entropy(adj):
    """
    计算子图的冯诺依曼熵，考虑组的大小对纠缠熵的影响
    :param adj: 子图的邻接矩阵
    :return: 冯诺依曼熵
    """
    n = adj.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 0.0  # 单个节点的熵为0

    # 计算度矩阵
    degrees = np.sum(adj, axis=1)
    D = np.diag(degrees)

    # 计算拉普拉斯矩阵
    L = D - adj

    # 归一化拉普拉斯矩阵
    # 避免度为0的节点（孤立点）导致除以0
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees + 1e-10))
    L_norm = D_inv_sqrt @ L @ D_inv_sqrt

    # 计算密度矩阵
    beta = 1.0  # 温度参数
    rho = expm(-beta * L_norm)
    # Z = np.trace(rho)
    Z = 1

    # 归一化密度矩阵
    if Z > 0:
        rho = rho / Z
    else:
        rho = np.eye(n) / n  # 退化为完全混合态

    # 计算冯诺依曼熵
    # 特征分解方法更稳定
    eigvals = np.linalg.eigvalsh(rho)
    # 过滤掉非常小的特征值
    # eigvals = eigvals[eigvals > 1e-10]
    entropy = -np.sum(eigvals * np.log2(eigvals))

    # 调整熵值，使其与组的大小相关，但影响较小
    # 组的大小越小，纠缠熵越小，但影响不大
    adjusted_entropy = entropy * ((1/n) ** 0.125)
    return adjusted_entropy

def evaluate_partition_by_entropy(partition, adj):
    """
    评估划分的质量（总冯诺依曼熵）
    :param partition: 划分方案
    :param adj: 邻接矩阵
    :return: 总冯诺依曼熵
    """
    total_entropy = 0.0

    for group in partition:
        if len(group) == 0:
            continue

        # 提取子图的邻接矩阵
        sub_adj = adj[np.ix_(group, group)]

        # 计算子图的冯诺依曼熵
        entropy = compute_von_neumann_entropy(sub_adj)
        total_entropy += entropy
    print(partition, "\t", total_entropy)
    return total_entropy


def visualize_graph(adj, groups=None):
    """
    可视化图结构
    :param adj: 邻接矩阵
    :param groups: 分组方案
    """
    n = adj.shape[0]
    G = nx.Graph()

    # 添加节点
    for i in range(n):
        G.add_node(i)

    # 添加边（只显示权重大于0的边）
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j] > 0:
                G.add_edge(i, j, weight=adj[i][j])

    # 布局
    pos = nx.spring_layout(G)

    # 如果没有分组，所有节点同色
    if groups is None:
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=800)
    else:
        # 为不同分组使用不同颜色
        colors = plt.cm.tab10(np.linspace(0, 1, len(groups)))
        for idx, group in enumerate(groups):
            nx.draw_networkx_nodes(G, pos, nodelist=group,
                                   node_color=[colors[idx]],
                                   node_size=800)

    # 绘制边
    nx.draw_networkx_edges(G, pos, width=1.0, alpha=0.5)

    # 绘制节点标签
    labels = {i: f'x{i}' for i in range(n)}
    nx.draw_networkx_labels(G, pos, labels, font_size=16)

    # 绘制边权重
    edge_labels = {(i, j): f'{adj[i][j]:.1f}'
                   for i, j in G.edges() if adj[i][j] > 0}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=10)

    plt.title("量子比特纠缠关系图")
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def find_optimal_partition(bqm, n, min_groups=2):
    """
    寻找最优划分方案（基于冯诺依曼熵）
    :param bqm: 二元二次模型
    :param n: 变量数量
    :param min_groups: 最小分组数
    :return: 最优划分方案
    """
    # 1. 构建邻接矩阵
    adj = build_adjacency_matrix(bqm, n)
    print("邻接矩阵:")
    print(adj)
    print("\nSingle-PQAOA分组情况及纠缠熵为：")
    Single_PQAOA_partition = [[]]
    for i in range(n):
        Single_PQAOA_partition[0].append(i)
    evaluate_partition_by_entropy(Single_PQAOA_partition, adj)
    print()

    # 可视化图结构
    visualize_graph(adj)

    # 2. 生成所有可能划分
    partitions = generate_partitions(n, min_groups)
    print(f"共生成 {len(partitions)} 种划分方案")

    # 3. 评估所有划分
    best_partition = None
    best_entropy = -np.inf
    for partition in partitions:
        total_entropy = evaluate_partition_by_entropy(partition, adj)
        # 更新最佳划分
        if total_entropy > best_entropy:
            best_entropy = total_entropy
            best_partition = partition

    # 4. 计算切割损失
    total_weight = calculate_total_weight(adj)

    # 计算组内权重和（用于对比）
    inner_weight = 0
    for group in best_partition:
        size = len(group)
        for i in range(size):
            for j in range(i + 1, size):
                u = group[i]
                v = group[j]
                inner_weight += adj[u][v]

    cut_loss = total_weight - inner_weight

    print(f"总权重: {total_weight:.2f}")
    print(f"组内权重和: {inner_weight:.2f}")
    print(f"切割损失: {cut_loss:.2f} ({cut_loss / total_weight * 100:.1f}%)")
    print(f"总冯诺依曼熵: {best_entropy:.4f}")
    print(f"最优分组数: {len(best_partition)}")

    # 输出每个子图的冯诺依曼熵
    print("\n各子图的冯诺依曼熵详情:")
    for i, group in enumerate(best_partition):
        sub_adj = adj[np.ix_(group, group)]
        entropy = compute_von_neumann_entropy(sub_adj)
        group_vars = [f'x{j}' for j in group]
        print(f"组{i+1} {group_vars}:")
        print(f"  节点数: {len(group)}")
        print(f"  子图邻接矩阵:\n{sub_adj}")
        print(f"  冯诺依曼熵: {entropy:.6f}\n")

    # 可视化最佳分组
    visualize_graph(adj, best_partition)

    return best_partition


# 示例使用（可集成到原代码中）
if __name__ == "__main__":
    # ===== 1. 参数设置（与原始问题相同）=====
    units_powers = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
    units_costs_a = {"1": 1.8, "2": 0.2, "3": 0.4, "4": 0.5, "5": 0.9, "6": 0.7}
    units_costs_b = {"1": 0.18, "2": 0.02, "3": 0.04, "4": 0.05, "5": 0.09, "6": 0.07}
    units_costs_c = {"1": 18, "2": 2, "3": 4, "4": 5, "5": 9, "6": 7}
    minimum_power = 16
    units = list(units_costs_a.keys())
    n = len(units)

    # ===== 2. 构建QUBO模型（与原始问题相同）=====
    Lambda = 15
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

    # ===== 3. 寻找最优分组方案 =====
    print("\n===== 开始寻找最优分组方案 =====")
    optimal_partition = find_optimal_partition(bqm, n, min_groups=2)
    # 打印结果
    print("\n最优分组方案:")
    for i, group in enumerate(optimal_partition):
        group_vars = [f'x{j}' for j in group]
        print(f"组{i + 1}: {group_vars}")

    print("\n分组依据:")
    print("1. 基于QUBO模型的二次项系数构建连通图")
    print("2. 邻接矩阵元素表示变量间的纠缠强度（绝对值）")
    print("3. 目标：最大化所有子图的冯诺依曼熵之和")
    print("4. 遍历所有可能划分（分组数≥2），选择总熵最大的方案")