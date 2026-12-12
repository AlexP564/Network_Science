import os
import igraph as ig
import math
import leidenalg
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import colorsys
import networkx as nx
from collections import defaultdict
from sklearn.metrics.cluster import entropy
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

def get_colors(X):
    """Return X visually distinct colors as rgba strings."""
    colors = []
    for i in range(X):
        # Use HSL space to evenly space hues
        hue = i / X  # between 0 and 1
        r, g, b = colorsys.hsv_to_rgb(hue, 0.6, 0.9)  # saturation=0.6, value=0.9
        r, g, b = int(r*255), int(g*255), int(b*255)
        colors.append(f"rgba({r},{g},{b},0.7)")
    return colors

def nx_to_igraph(G):
    mapping = {v: i for i, v in enumerate(G.nodes())}
    edges = [(mapping[u], mapping[v]) for u, v in G.edges()]
    g = ig.Graph(edges=edges, directed=False)
    g.vs["name"] = list(mapping.keys())
    return g


def leiden_partition(g, gamma, seed):
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=gamma,
        n_iterations=10,
        seed=seed
    )
    return np.array(part.membership), part.quality()

def get_best_leiden_partition(g, gamma, runs=20):
    best_q = -1
    best = None
    for seed in range(runs):
        m, q = leiden_partition(g, gamma, seed)
        if q > best_q:
            best_q = q
            best = m
    return best


def build_communities(labels):
    comms = defaultdict(set)
    for i, c in enumerate(labels):
        comms[c].add(i)
    return comms

def top_n_comms(labels, N=10):
    counts = Counter([c for c in labels if c >= 0])
    top_comms = set([c for c, _ in counts.most_common(N)])
    return top_comms

def agreement_with_reference(ref, memberships):
    n = len(ref)
    agree = np.zeros(n, dtype=int)
    ref_comms = build_communities(ref)

    for run in memberships:
        run_comms = build_communities(run)
        mapping = {}

        for r_id, r_nodes in run_comms.items():
            best_ref, best_val = None, 0
            for ref_id, ref_nodes in ref_comms.items():
                inter = len(r_nodes & ref_nodes)
                if inter == 0:
                    continue
                j = inter / len(r_nodes | ref_nodes)
                if j > best_val:
                    best_ref, best_val = ref_id, j
            if best_val > 0:
                mapping[r_id] = best_ref

        for i in range(n):
            if mapping.get(run[i]) == ref[i]:
                agree[i] += 1

    return agree / len(memberships)

def run_leiden(g, gamma, runs=20):
    parts = []
    for seed in range(runs):
        m, _ = leiden_partition(g, gamma, seed)
        parts.append(m)
    return np.array(parts)

def consensus_partition(g, gamma, runs=20, agree_thr=0.6):
    ref = get_best_leiden_partition(g, gamma, runs)
    runs_part = run_leiden(g, gamma, runs)
    agreement = agreement_with_reference(ref, runs_part)

    consensus = ref.copy()
    consensus[agreement < agree_thr] = -1   # unstable nodes
    return consensus, agreement

def variation_of_information(x, y):
    n = len(x)

    Hx = entropy(np.bincount(x)) / math.log(2)
    Hy = entropy(np.bincount(y)) / math.log(2)

    joint = defaultdict(int)
    for i in range(n):
        joint[(x[i], y[i])] += 1

    I = 0.0
    for (a, b), v in joint.items():
        pa = np.sum(x == a) / n
        pb = np.sum(y == b) / n
        pab = v / n
        I += pab * math.log(pab / (pa * pb), 2)

    return Hx + Hy - 2 * I

def community_sets(labels):
    comms = defaultdict(set)
    for i, c in enumerate(labels):
        comms[c].add(i)
    return comms

def jaccard(a, b):
    return len(a & b) / len(a | b)

def load_consensus(path):
    if not os.path.exists(path):
        return None

    data = np.load(path, allow_pickle=False)

    return {
        "labels": data["labels"].astype(np.int32),
        "agreement": data["agreement"].astype(float),
        "node_ids": data["node_ids"].astype(np.int64)
    }

def save_consensus(path, labels, agreement, node_ids):
    np.savez_compressed(
        path,
        labels=labels,
        agreement=agreement,
        node_ids=np.array(node_ids)
    )

# Sankey Flows for TopX communities
def build_sankey(cons1, cons2, min_flow=100):
    C1 = community_sets(cons1)
    C2 = community_sets(cons2)

    labels = []
    label_map = {}

    # Left side (t0)
    for c in C1:
        label_map[("t0", c)] = len(labels)
        labels.append(f"t0_{c}")

    # Right side (t1)
    for c in C2:
        label_map[("t1", c)] = len(labels)
        labels.append(f"t1_{c}")

    source = []
    target = []
    value = []

    for i, nodes_i in C1.items():
        for j, nodes_j in C2.items():
            flow = len(nodes_i & nodes_j)
            if flow >= min_flow:
                source.append(label_map[("t0", i)])
                target.append(label_map[("t1", j)])
                value.append(flow)

    return labels, source, target, value

PREPARE_GRAPHS = False

# Enable to recalculate best gamma val (Note: takes quite long)
CALCULATE_BEST_GAMMA = False
best_gamma = 2.0

# If true best communities are calculated
march_cons = "amazon0312_consensus.npz"
jun_cons = "amazon0601_consensus.npz"
CALCULATE_COMMUNITIES=False

if PREPARE_GRAPHS:
    G_mar = nx.read_edgelist('./Dataset/Amazon0312.txt', nodetype=int)
    G_mar.remove_edges_from(nx.selfloop_edges(G_mar))
    G_jun = nx.read_edgelist('./Dataset/Amazon0601.txt', nodetype=int)
    G_jun.remove_edges_from(nx.selfloop_edges(G_jun))

    # retain only nodes that exist in both graphs
    V_common = set(G_mar.nodes()) & set(G_jun.nodes())
    G_mar = G_mar.subgraph(V_common).copy()
    G_jun = G_jun.subgraph(V_common).copy()

    G_mar = nx_to_igraph(G_mar)
    G_jun = nx_to_igraph(G_jun)

if CALCULATE_BEST_GAMMA:
    print("Scanning resolution parameter...")
    gammas = np.linspace(0.5, 2.0, 10)
    gamma_vi = {}
    for g in gammas:
        parts = run_leiden(G_mar, g, runs=10)
        vis = []
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                vis.append(variation_of_information(parts[i], parts[j]))
        gamma_vi[g] = np.mean(vis)
        print(f"gamma={g:.2f}  VI={gamma_vi[g]:.4f}")

    best_gamma = min(gamma_vi, key=gamma_vi.get)
    print("Best gamma:", best_gamma)

if CALCULATE_COMMUNITIES:
    print("Running Leiden multiple times for consensus...")
    cons1, agree1 = consensus_partition(G_mar, best_gamma, runs=20)
    cons2, agree2 = consensus_partition(G_jun, best_gamma, runs=20)

    nmi = normalized_mutual_info_score(cons1, cons2)
    print("NMI:", nmi)
    ari = adjusted_rand_score(cons1, cons2)
    print("ARI:", ari)


    node_ids_mar = np.array(G_mar.vs["name"], dtype=np.int64)
    node_ids_jun = np.array(G_jun.vs["name"], dtype=np.int64)

    save_consensus(path=march_cons, labels=cons1, agreement=agree1, node_ids=node_ids_mar)
    save_consensus(path=jun_cons, labels=cons2, agreement=agree2, node_ids=node_ids_jun)

cons1 = load_consensus(march_cons)["labels"]
cons2 = load_consensus(jun_cons)["labels"]  

C1 = community_sets(cons1)
C2 = community_sets(cons2)

overlap = {}
for i, c1 in C1.items():
    for j, c2 in C2.items():
        overlap[(i, j)] = jaccard(c1, c2)

matches = {}
used2 = set()

for i in C1:
    best_j, best_val = None, 0.0
    for j in C2:
        if j not in used2 and overlap[(i, j)] > best_val:
            best_j, best_val = j, overlap[(i, j)]
    if best_val > 0:
        matches[i] = (best_j, best_val)
        used2.add(best_j)


events = defaultdict(int)

for i, c1 in C1.items():
    if i not in matches:
        events["death"] += 1
        continue

    j, score = matches[i]
    size_change = len(C2[j]) - len(c1)

    if score > 0.7:
        if abs(size_change) < 0.1 * len(c1):
            events["stable"] += 1
        else:
            events["growth/shrink"] += 1
    elif score > 0.3:
        events["split/merge"] += 1
    else:
        events["unstable"] += 1

print("\nCommunity events:")
for k, v in events.items():
    print(f"{k:15s}: {v}")


NR_COMMS = 10
top_mar = top_n_comms(cons1, NR_COMMS)
top_jun = top_n_comms(cons2, NR_COMMS)

C1 = {c: nodes for c, nodes in C1.items() if c in top_mar}
C2 = {c: nodes for c, nodes in C2.items() if c in top_jun}

labels = []
label_map = {}

# Left side
for c in C1:
    label_map[("t0", c)] = len(labels)
    labels.append(f"{c}")

# Right side
for c in C2:
    label_map[("t1", c)] = len(labels)
    labels.append(f"{c}")

sources, targets, values, link_colors = [], [], [], []

for i, nodes_i in C1.items():
    for j, nodes_j in C2.items():
        flow = len(nodes_i & nodes_j)
        if flow > 0:
            sources.append(label_map[("t0", i)])
            targets.append(label_map[("t1", j)])
            values.append(flow)

color_palette = get_colors(NR_COMMS)
link_colors = [color_palette[i % NR_COMMS] for i in sources]


fig = go.Figure(go.Sankey(
    arrangement="snap",
    node=dict(
        pad=15,
        thickness=20,
        line=dict(color="black", width=0.5),
        label= labels
    ),
    link=dict(
        color=link_colors,
        source=sources,
        target=targets,
        value=values
    )
))

fig.update_layout(
    title_text="Leiden Community Evolution: March -> June",
    font_size=10
)
fig.show()