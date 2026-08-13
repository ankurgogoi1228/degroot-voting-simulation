import math
import random

# ---------- Helper functions ----------

def parse_candidates(m):
    candidates = []
    for i in range(m):
        if i < 26:
            candidates.append(chr(ord('a') + i))
        else:
            candidates.append(f"c{i-25}")
    return candidates

def normalized_borda_weights(m):
    weights = [(m - r) / (m * (m - 1) / 2) for r in range(1, m + 1)]
    return weights

def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(a * a for a in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

def matrix_multiply(A, B):
    n = len(A)
    k = len(B)
    m = len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            C[i][j] = sum(A[i][r] * B[r][j] for r in range(k))
    return C

def find_components(mask, n, adj):
    nodes = [i for i in range(n) if mask >> i & 1]
    visited = set()
    components = []
    for node in nodes:
        if node not in visited:
            stack = [node]
            comp = 0
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                comp |= (1 << u)
                for v in adj[u]:
                    if (mask >> v & 1) and v not in visited:
                        stack.append(v)
            components.append(comp)
    return components

# ---------- Graph generators ----------

def random_connected_graph(n):
    adj = [[] for _ in range(n)]
    edges = set()
    vertices = list(range(n))
    random.shuffle(vertices)
    for idx in range(1, n):
        u = vertices[idx]
        v = random.choice(vertices[:idx])
        if u > v:
            u, v = v, u
        edges.add((u, v))
        adj[u].append(v)
        adj[v].append(u)

    p = random.uniform(0.1, 0.4)
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) not in edges and random.random() < p:
                edges.add((i, j))
                adj[i].append(j)
                adj[j].append(i)
    return adj, edges

def star_graph(n, center):
    adj = [[] for _ in range(n)]
    edges = set()
    for i in range(n):
        if i != center:
            u, v = min(center, i), max(center, i)
            edges.add((u, v))
            adj[center].append(i)
            adj[i].append(center)
    return adj, edges

def complete_graph(n):
    adj = [[] for _ in range(n)]
    edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            edges.add((i, j))
            adj[i].append(j)
            adj[j].append(i)
    return adj, edges

def path_graph(order):
    n = len(order)
    adj = [[] for _ in range(n)]
    edges = set()
    for k in range(len(order) - 1):
        u, v = order[k], order[k + 1]
        if u > v:
            u, v = v, u
        edges.add((u, v))
        adj[order[k]].append(order[k + 1])
        adj[order[k + 1]].append(order[k])
    return adj, edges

def erdos_renyi_graph(n, p=0.25):
    '''Generates a random graph where each edge exists with probability p.
       This natively allows for isolated nodes and disconnected components,
       representing realistic organic fragmented networks.'''
    adj = [[] for _ in range(n)]
    edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            if random.random() < p:
                edges.add((i, j))
                adj[i].append(j)
                adj[j].append(i)
    return adj, edges

# ---------- Profile generators ----------

def random_preferences(n, m, candidates):
    weights = normalized_borda_weights(m)
    X0 = []
    for _ in range(n):
        ranking = candidates[:]
        random.shuffle(ranking)
        row = [0.0] * m
        for rank, cand in enumerate(ranking):
            idx = candidates.index(cand)
            row[idx] = weights[rank]
        X0.append(row)
    return X0

def generate_close_profile(n, m, candidates):
    weights = normalized_borda_weights(m)
    best_X0 = None
    best_margin = float('inf')

    for _ in range(200):
        X0 = random_preferences(n, m, candidates)
        scores = [sum(X0[i][j] for i in range(n)) for j in range(m)]
        sorted_scores = sorted(scores, reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]
        if margin < best_margin and margin > 1e-9:
            best_margin = margin
            best_X0 = X0

    return best_X0, best_margin

# ---------- Core computation ----------

def compute_game_values(X0, adj, edges, epsilon):
    n = len(X0)

    v_cache = [0.0] * (1 << n)
    for mask in range(1, 1 << n):
        size = bin(mask).count("1")
        total = size  
        for i in range(n):
            if mask >> i & 1:
                for j in range(i + 1, n):
                    if mask >> j & 1:
                        total += 2 * cosine_similarity(X0[i], X0[j])
        v_cache[mask] = total + epsilon

    vg_full = [0.0] * (1 << n)
    for mask in range(1, 1 << n):
        comps = find_components(mask, n, adj)
        vg_full[mask] = sum(v_cache[comp] for comp in comps)

    Y = [0.0] * n
    for i in range(n):
        for subset_mask in range(1 << n):
            if subset_mask >> i & 1:
                continue
            s = bin(subset_mask).count("1")
            weight = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
            marginal = vg_full[subset_mask | (1 << i)] - vg_full[subset_mask]
            Y[i] += weight * marginal

    edge_list = list(edges)
    e = len(edge_list)
    if e == 0:
        return Y, {}, []

    vstar = [0.0] * (1 << e)
    for L_mask in range(1 << e):
        adj_L = [[] for _ in range(n)]
        for idx, (u, v) in enumerate(edge_list):
            if L_mask >> idx & 1:
                adj_L[u].append(v)
                adj_L[v].append(u)
        full_mask = (1 << n) - 1
        comps = find_components(full_mask, n, adj_L)
        vstar[L_mask] = sum(v_cache[comp] for comp in comps)

    Phi = [0.0] * e
    for idx in range(e):
        for L_mask in range(1 << e):
            if L_mask >> idx & 1:
                continue
            s = bin(L_mask).count("1")
            weight = math.factorial(s) * math.factorial(e - s - 1) / math.factorial(e)
            marginal = vstar[L_mask | (1 << idx)] - vstar[L_mask]
            Phi[idx] += weight * marginal

    pi = {}
    for idx, (u, v) in enumerate(edge_list):
        pi[(u, v)] = 0.5 * Phi[idx]
        pi[(v, u)] = 0.5 * Phi[idx]

    return Y, pi, Phi

def build_trust_matrix(Y, pi, adj, n):
    D = [Y[i] for i in range(n)]
    for i in range(n):
        for j in adj[i]:
            if (i, j) in pi:
                D[i] += pi[(i, j)]

    W = [[0.0] * n for _ in range(n)]
    for i in range(n):
        W[i][i] = Y[i] / D[i]
        for j in adj[i]:
            if (i, j) in pi:
                W[i][j] = pi[(i, j)] / D[i]

    return W, D

def compute_winner(scores, candidates):
    max_score = max(scores)
    idx = scores.index(max_score)
    return candidates[idx], idx

def aggregate_scores(X, n, m):
    return [sum(X[i][j] for i in range(n)) for j in range(m)]

def run_dynamics_until_convergence(W, X0, tol=1e-9, max_iter=1000):
    X = [row[:] for row in X0]
    X_history = [X]
    iters = 0

    for t in range(1, max_iter + 1):
        X_new = matrix_multiply(W, X)
        diff = max(
            abs(X_new[i][j] - X[i][j])
            for i in range(len(X))
            for j in range(len(X[0]))
        )
        X = X_new
        X_history.append(X)
        iters = t
        if diff < tol:
            break

    return X, iters, X_history

def is_valid(Y, Phi):
    if any(y <= 0 for y in Y):
        return False
    if any(phi < -1e-9 for phi in Phi):
        return False
    return True

# ---------- Search for winner flip ----------

def try_winner_flip(X0, candidates, n, m, epsilon):
    init_scores = aggregate_scores(X0, n, m)
    init_winner, _ = compute_winner(init_scores, candidates)

    graphs_to_try = []

    for center in range(n):
        graphs_to_try.append(star_graph(n, center))

    for _ in range(min(50, math.factorial(min(n, 8)))):
        order = list(range(n))
        random.shuffle(order)
        graphs_to_try.append(path_graph(order))

    graphs_to_try.append(complete_graph(n))

    for _ in range(100):
        graphs_to_try.append(random_connected_graph(n))
        
    # --- NEW: Organic/Fragmented Networks ---
    # Erdős-Rényi graphs naturally create isolated nodes and disjoint factions
    for _ in range(100):
        graphs_to_try.append(erdos_renyi_graph(n, random.uniform(0.1, 0.4)))

    random.shuffle(graphs_to_try)

    for adj, edges in graphs_to_try:
        Y, pi, Phi = compute_game_values(X0, adj, edges, epsilon)

        if not is_valid(Y, Phi):
            continue

        W, D = build_trust_matrix(Y, pi, adj, n)
        X_final, iterations, X_history = run_dynamics_until_convergence(W, X0)
        fin_scores = aggregate_scores(X_final, n, m)
        fin_winner, _ = compute_winner(fin_scores, candidates)

        # Ensure the flip didn't just happen instantly on iteration 1
        # (Looking for scenarios where communication takes time to propagate)
        flip_t = -1
        for t in range(1, len(X_history)):
            scores_t = aggregate_scores(X_history[t], n, m)
            winner_t, _ = compute_winner(scores_t, candidates)
            if winner_t != init_winner:
                flip_t = t
                break

        if fin_winner != init_winner and flip_t > 0:
            return {
                'adj': adj,
                'edges': edges,
                'W': W,
                'D': D,
                'Y': Y,
                'pi': pi,
                'Phi': Phi,
                'X_final': X_final,
                'init_scores': init_scores,
                'fin_scores': fin_scores,
                'init_winner': init_winner,
                'fin_winner': fin_winner,
                'epsilon': epsilon,
                'iterations': iterations,
                'X_history': X_history,
                'flip_iteration': flip_t
            }

    return None