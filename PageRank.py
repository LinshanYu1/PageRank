import numpy as np


def pagerank(links, d=0.85, max_iter=100, tol=1e-6):
    """
    实现PageRank算法

    参数:
        links: 字典，键为网页节点，值为该节点指向的网页列表（出链）
        d: 阻尼系数（随机跳转概率为1-d），通常取0.85
        max_iter: 最大迭代次数
        tol: 收敛阈值，当迭代前后的PageRank值变化小于tol时停止

    返回:
        ranks: 字典，键为网页节点，值为对应的PageRank值
    """
    # 获取所有网页节点
    nodes = list(links.keys())
    n = len(nodes)
    if n == 0:
        return {}

    # 构建转移矩阵（状态转移概率）
    # 矩阵行：当前网页，列：目标网页，值：从行网页跳转到列网页的概率
    transition = np.zeros((n, n))
    node_index = {node: i for i, node in enumerate(nodes)}  # 节点到索引的映射

    for i, node in enumerate(nodes):
        out_links = links[node]
        if not out_links:  # 若网页无出链，假设它能跳转到所有网页（包括自身）
            transition[i, :] = 1 / n
        else:  # 有出链时，均匀分配概率到每个出链
            for neighbor in out_links:
                j = node_index[neighbor]
                transition[i, j] += 1 / len(out_links)

    # 初始化PageRank值（均匀分布）
    ranks = np.ones(n) / n

    # 迭代计算PageRank
    for _ in range(max_iter):
        # 计算新的PageRank值：d*M^T*r + (1-d)/n（M为转移矩阵，r为当前rank）
        new_ranks = d * np.dot(transition.T, ranks) + (1 - d) / n

        # 判断是否收敛（所有节点的变化都小于阈值）
        if np.linalg.norm(new_ranks - ranks) < tol:
            ranks = new_ranks
            break

        ranks = new_ranks

    # 转换为字典返回
    return {node: ranks[i] for i, node in enumerate(nodes)}


# 示例：网页链接关系
if __name__ == "__main__":
    # 定义网页链接结构：键是网页，值是该网页指向的网页列表
    web_links = {
        "A": ["B", "C"],  # A指向B和C
        "B": ["C"],  # B指向C
        "C": ["A", "B"],  # C指向A和B
        "D": ["C"]  # D指向C（D无入链，但会被随机跳转访问）
    }

    # 计算PageRank
    ranks = pagerank(web_links, d=0.85)

    # 按PageRank值降序输出
    print("PageRank结果（降序）：")
    for node, rank in sorted(ranks.items(), key=lambda x: x[1], reverse=True):
        print(f"{node}: {rank:.4f}")