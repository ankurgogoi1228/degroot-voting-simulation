import math
import random

def parse_candidates(m):
    candidates = []
    for i in range(m):
        if i < 26:
            candidates.append(chr(ord('a') + i))
        else:
            candidates.append(f"c{i-25}")
    return candidates

def get_psr_weights(m, rule="Borda Count", custom_weights=None):
    """Generates the Positional Scoring Rule (PSR) vectors."""
    if rule == "Borda Count":
        # Using strict positive sequence (m, m-1... 1)
        w = [(m - r) for r in range(0, m)] 
    elif rule == "Plurality":
        w = [1.0] + [0.0] * (m - 1)
    elif rule == "Anti plurality":
        w = [1.0] * (m - 1) + [0.0]
    elif rule == "Dowdall":
        w = [1.0 / r for r in range(1, m + 1)]
    elif rule == "Custom" and custom_weights:
        w = custom_weights
    else:
        w = [(m - r) for r in range(0, m)]
    
    # Normalize the vector so it sums to 1
    total = sum(w)
    if total == 0: return [1.0 / m] * m
    return [x / total for x in w]

def calculate_alignment(x_i, x_j, norm_p_sq):
    """Calculates Preference Alignment (s_ij)"""
    if norm_p_sq == 0: return 0.0
    dot = sum(a * b for a, b in zip(x_i, x_j))
    return dot / norm_p_sq

def get_reachable_nodes(start_node, active_edges):
    """Finds all reachable nodes from a start node using paths of length >= 1"""
    visited = set()
    stack = [start_node]
    reachable = set()
    
    # Initial outgoing connections
    front = [v for u, v in active_edges if u == start_node]
    for v in front:
        if v not in visited:
            visited.add(v)
            reachable.add(v)
            stack.append(v)
            
    # Traversal
    while stack:
        curr = stack.pop()
        for u, v in active_edges:
            if u == curr and v not in visited:
                visited.add(v)
                reachable.add(v)
                stack.append(v)
                
    return reachable

def exact_shapley_reachability(i, E_relevant, alignments):
    e = len(E_relevant)
    if e == 0: return {}
    
    # Precompute subset reachability values to vastly improve execution speed
    v_cache = {}
    for mask in range(1 << e):
        active = [E_relevant[idx] for idx in range(e) if (mask >> idx) & 1]
        reach = get_reachable_nodes(i, active)
        v_cache[mask] = sum(alignments[j] for j in reach)
        
    phi = {edge: 0.0 for edge in E_relevant}
    for idx in range(e):
        edge = E_relevant[idx]
        for mask in range(1 << e):
            if (mask >> idx) & 1:
                continue
            s = bin(mask).count("1")
            weight = math.factorial(s) * math.factorial(e - s - 1) / math.factorial(e)
            marginal = v_cache[mask | (1 << idx)] - v_cache[mask]
            phi[edge] += weight * marginal
            
    return phi

def approx_shapley_reachability(i, E_relevant, alignments, iterations=1000):
    """Monte Carlo approach for Reachability Game on dense directed networks"""
    phi = {edge: 0.0 for edge in E_relevant}
    e = len(E_relevant)
    if e == 0: return phi
    
    for _ in range(iterations):
        perm = list(E_relevant)
        random.shuffle(perm)
        active = []
        curr_val = 0.0
        for edge in perm:
            active.append(edge)
            reach = get_reachable_nodes(i, active)
            new_val = sum(alignments[j] for j in reach)
            marginal = new_val - curr_val
            phi[edge] += marginal
            curr_val = new_val
            
    for edge in E_relevant:
        phi[edge] /= iterations
        
    return phi

def compute_game_values_directed(X0, edges, p_weights):
    n = len(X0)
    norm_p_sq = sum(x**2 for x in p_weights)
    
    # Generate Preference Alignment Matrix
    s = [[calculate_alignment(X0[i], X0[j], norm_p_sq) for j in range(n)] for i in range(n)]
    
    E = set(edges)
    for i in range(n): E.add((i, i))
        
    T = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        reachable_nodes = set([i])
        changed = True
        while changed:
            changed = False
            for u, v in E:
                if u in reachable_nodes and v not in reachable_nodes:
                    reachable_nodes.add(v)
                    changed = True
                    
        E_relevant = [(u, v) for (u, v) in E if u in reachable_nodes]
        
        # Switch to approximated Shapley for dense graphs to maintain performance
        if len(E_relevant) <= 12:
            phi = exact_shapley_reachability(i, E_relevant, s[i])
        else:
            phi = approx_shapley_reachability(i, E_relevant, s[i], iterations=1000)
            
        D_i = phi.get((i, i), 0.0)
        for j in range(n):
            if j != i and (i, j) in E:
                D_i += phi.get((i, j), 0.0)
                
        if D_i > 1e-9:
            T[i][i] = phi.get((i, i), 0.0) / D_i
            for j in range(n):
                if j != i and (i, j) in E:
                    T[i][j] = phi.get((i, j), 0.0) / D_i
        else:
            T[i][i] = 1.0 
            
    return T, s

def matrix_multiply(A, B):
    n = len(A)
    k = len(B)
    m = len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            C[i][j] = sum(A[i][r] * B[r][j] for r in range(k))
    return C

def aggregate_scores(X, n, m):
    return [sum(X[i][j] for i in range(n)) for j in range(m)]

def compute_winner(scores, candidates):
    max_score = max(scores)
    idx = scores.index(max_score)
    return candidates[idx], idx

def random_directed_graph(n, p=0.4):
    edges = set()
    for i in range(n):
        for j in range(n):
            if i != j and random.random() < p:
                edges.add((i, j))
    return edges

def generate_close_profile_directed(n, m, candidates, p_weights):
    best_X0 = None
    best_margin = float('inf')

    for _ in range(100):
        X0 = []
        for _ in range(n):
            ranking = candidates[:]
            random.shuffle(ranking)
            row = [0.0] * m
            for rank, cand in enumerate(ranking):
                idx = candidates.index(cand)
                row[idx] = p_weights[rank]
            X0.append(row)
            
        scores = aggregate_scores(X0, n, m)
        sorted_scores = sorted(scores, reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]
        
        if margin < best_margin and margin > 1e-9:
            best_margin = margin
            best_X0 = X0

    return best_X0, best_margin

def run_dynamics_until_convergence(T, X0, tol=1e-9, max_iter=1000):
    X = [row[:] for row in X0]
    X_history = [X]
    iters = 0

    for t in range(1, max_iter + 1):
        X_new = matrix_multiply(T, X)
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

def try_winner_flip_directed(X0, candidates, n, m, p_weights, network_pref):
    init_scores = aggregate_scores(X0, n, m)
    init_winner, _ = compute_winner(init_scores, candidates)

    graphs_to_try = []
    
    # Inject diverse directed topologies
    for _ in range(50):
        if network_pref == "Fragmented (Must have isolated nodes)":
            graphs_to_try.append(random_directed_graph(n, p=0.15))
        elif network_pref == "Fully Connected (All nodes)":
            graphs_to_try.append(random_directed_graph(n, p=0.8))
        else:
            graphs_to_try.append(random_directed_graph(n, p=random.uniform(0.2, 0.6)))

    if network_pref == "Fragmented (Must have isolated nodes)":
        graphs_to_try.append(set()) 
        
    for edges in graphs_to_try:
        T, s = compute_game_values_directed(X0, edges, p_weights)
        
        X_final, iterations, X_history = run_dynamics_until_convergence(T, X0)
        fin_scores = aggregate_scores(X_final, n, m)
        fin_winner, _ = compute_winner(fin_scores, candidates)

        # Checking if iteration convergence takes time and successfully flips
        flip_t = -1
        for t in range(1, len(X_history)):
            scores_t = aggregate_scores(X_history[t], n, m)
            winner_t, _ = compute_winner(scores_t, candidates)
            if winner_t != init_winner:
                flip_t = t
                break

        if fin_winner != init_winner and flip_t > 0:
            return {
                'edges': edges,
                'T': T,
                's': s,
                'X_final': X_final,
                'init_scores': init_scores,
                'fin_scores': fin_scores,
                'init_winner': init_winner,
                'fin_winner': fin_winner,
                'iterations': iterations,
                'X_history': X_history,
                'flip_iteration': flip_t
            }

    return None
