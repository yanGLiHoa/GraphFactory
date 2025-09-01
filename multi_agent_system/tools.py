import networkx as nx


def find_hamilton_path(graph, path=None, verbose=False):
    """
    查找有向图或无向图的哈密尔顿路径（回溯法）
    :param graph: NetworkX图对象（可为有向或无向）。
                  对于无向图，将使用graph.neighbors()。
                  对于有向图，将使用graph.successors()。
    :param path: 当前路径（递归用）
    :param verbose: 是否打印调试信息
    :return: 哈密尔顿路径列表（如存在），否则返回None
    """
    if path is None:
        path = []

    # 递归终止条件：如果路径长度等于图中节点总数，则找到哈密顿路径
    if len(path) == len(graph.nodes()):
        if verbose:
            print("Found potential path:", path)
        return path.copy()  # 返回有效路径的副本

    # 如果是第一次调用（path为空），尝试所有可能的起点
    if not path:
        for node in graph.nodes():
            result = find_hamilton_path(graph, [node], verbose)
            if result:
                return result
    else:
        last_node = path[-1]

        # --- 核心修改部分 ---
        # 根据图的类型选择正确的获取邻居/后继的方法
        if graph.is_directed():
            # 获取有向图的后继节点
            neighbors_to_check = graph.successors(last_node)
            if verbose:
                print(f"Node {last_node} (Directed) successors: {list(neighbors_to_check)}")
        else:
            # 获取无向图的邻居节点
            neighbors_to_check = graph.neighbors(last_node)
            if verbose:
                print(f"Node {last_node} (Undirected) neighbors: {list(neighbors_to_check)}")
        # --- 核心修改部分结束 ---

        # 遍历当前节点的合法邻居
        for neighbor in neighbors_to_check:
            if neighbor not in path:  # 确保邻居没有在当前路径中
                path.append(neighbor)  # 将邻居添加到路径中
                if verbose:
                    print(f"Trying path: {path}")

                result = find_hamilton_path(graph, path, verbose)
                if result:
                    return result  # 如果找到路径，则返回

                path.pop()  # 回溯：如果没有找到路径，将最后一个节点从路径中移除

    return None  # 如果所有尝试都失败，返回None

# # 示例有向图
# edges = [
#     (4, 2),
#     (4, 3),
#     (4, 0),
#     (2, 4),
#     (3, 0),
#     (3, 5),
#     (3, 1),
#     (0, 3),
#     (5, 6),
#     (1, 2),
#     (6, 0)
# ]
# G = nx.DiGraph()
# G.add_edges_from(edges)
#
# # 查找哈密尔顿路径
# path = find_hamiltonian_path(G, verbose=True)
#
# if path:
#     print("Valid Hamiltonian Path:", path)
#     # 验证路径有效性
#     is_valid = all((path[i], path[i + 1]) in G.edges() for i in range(len(path) - 1))
#     print("Path is valid:", is_valid)
# else:
#     print("No Hamiltonian Path exists.")