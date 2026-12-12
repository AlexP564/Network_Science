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
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

def load_graph(path):
    return nx.read_edgelist(
        path,
        create_using=nx.Graph(),
        nodetype=int
    )


def nx_to_igraph(G):
    mapping = {node: i for i, node in enumerate(G.nodes())}
    edges = [(mapping[u], mapping[v]) for u, v in G.edges()]
    g = ig.Graph(edges=edges, directed=False)
    return g, mapping


def build_comms_and_index(labels):
    comms = defaultdict(set)
    for i, c in enumerate(labels):
        comms[c].add(i)
    keys = sorted(comms.keys())
    key_to_idx = {k: i for i, k in enumerate(keys)}
    return comms, key_to_idx

G1 = load_graph("./Dataset/Amazon0312.txt")
G2 = load_graph("./Dataset/Amazon0601.txt")

common_nodes = set(G1.nodes()).intersection(G2.nodes())

G1 = G1.subgraph(common_nodes).copy()
G2 = G2.subgraph(common_nodes).copy()

N = len(common_nodes)
print("Common nodes:", N)

node_to_idx = {node: i for i, node in enumerate(common_nodes)}

edges = []
weights = []

# --- intra-layer edges (t1) ---
for u, v in G1.edges():
    edges.append((node_to_idx[u], node_to_idx[v]))
    weights.append(1.0)

# --- intra-layer edges (t2) ---
offset = N
for u, v in G2.edges():
    edges.append((node_to_idx[u] + offset, node_to_idx[v] + offset))
    weights.append(1.0)

OMEGA = 6.0  # temporal coupling strength

for i in range(N):
    edges.append((i, i + offset))
    weights.append(OMEGA)

g = ig.Graph(edges=edges, directed=False)
g.es["weight"] = weights

print("Total nodes:", g.vcount())
print("Total edges:", g.ecount())

partition = leidenalg.find_partition(
    g,
    leidenalg.RBConfigurationVertexPartition,
    weights=g.es["weight"],
    resolution_parameter=1.0
)

labels = partition.membership

labels_t1 = labels[:N]
labels_t2 = labels[N:]

print("Communities t1:", len(set(labels_t1)))
print("Communities t2:", len(set(labels_t2)))

stable = sum(
    1 for i in range(N)
    if labels_t1[i] == labels_t2[i]
)

print("Node stability:", stable / N)

def build_comms(labels):
    comms = defaultdict(set)
    for i, c in enumerate(labels):
        comms[c].add(i)
    return comms

C1, idx1 = build_comms_and_index(labels_t1)
C2, idx2 = build_comms_and_index(labels_t2)

Contain = np.zeros((len(C1), len(C2)))

for c1_id, c1_nodes in C1.items():
    i = idx1[c1_id]
    for c2_id, c2_nodes in C2.items():
        j = idx2[c2_id]
        Contain[i, j] = len(c1_nodes & c2_nodes) / len(c1_nodes)

print("Containment matrix shape:", Contain.shape)
avg_containment = Contain.max(axis=1)  # best matching C2 for each C1
for i, val in enumerate(avg_containment):  # top 10
    print(f"C1[{i}] best containment in C2: {val:.2f}")

nmi = normalized_mutual_info_score(labels_t1, labels_t2)
ari = adjusted_rand_score(labels_t1, labels_t2)

print("\n--- COMMUNITY SIMILARITY ---")
print(f"NMI between t1 and t2: {nmi:.4f}")
print(f"ARI between t1 and t2: {ari:.4f}")

best_containment_per_C1 = Contain.max(axis=1)  

# Average across all C1 communities
avg_containment = best_containment_per_C1.mean()

print(f"Average community containment (t1 → t2): {avg_containment:.4f}")


best_containment_per_C1 = Contain.max(axis=1)
top_10_c1 = np.argsort(best_containment_per_C1)[-10:][::-1]
t1_labels = [f"C1[{c}]" for c in top_10_c1]

# C2 node labels + "Other"
t2_labels = [f"C2[{c}]" for c in C2.keys()]
other_label = "Other"
t2_labels_with_other = t2_labels + [other_label]

# Combine for Sankey
all_labels = t1_labels + t2_labels_with_other
label_to_idx = {label: i for i, label in enumerate(all_labels)}

def distinct_colors(n):
    """Generate n visually distinct colors."""
    colors = []
    for i in range(n):
        hue = i / n
        rgb = colorsys.hsv_to_rgb(hue, 0.6, 0.9)  # moderate saturation/value
        colors.append(f"rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})")
    return colors

t1_colors = distinct_colors(len(top_10_c1))
t1_color_map = {c1: t1_colors[i] for i, c1 in enumerate(top_10_c1)}
node_colors = ["lightgray"] * (len(t1_labels)  + len(t2_labels))
THRESH = 0.05  # fractions below this go to "Other"

sources = []
targets = []
values = []
fractions = []
link_colors = []

for c1 in top_10_c1:
    i = idx1[c1]
    other_value = 0.0
    other_fraction_sum = 0.0
    
    for c2_id, c2_nodes in C2.items():
        j = idx2[c2_id]
        fraction = Contain[i, j]
        weighted_value = fraction * len(C1[c1])
        
        if fraction >= THRESH:
            sources.append(label_to_idx[f"C1[{c1}]"])
            targets.append(label_to_idx[f"C2[{c2_id}]"])
            values.append(weighted_value)
            fractions.append(fraction)
            link_colors.append(t1_color_map[c1])
        else:
            other_value += weighted_value
            other_fraction_sum += fraction  # optional for hover
    
    # Add the "Other" block if there is any small fraction
    if other_value > 0:
        sources.append(label_to_idx[f"C1[{c1}]"])
        targets.append(label_to_idx[other_label])
        values.append(other_value)
        # show sum of small fractions in hover
        fractions.append(other_fraction_sum)
        link_colors.append(t1_color_map[c1])

fig = go.Figure(data=[go.Sankey(
    node=dict(
        pad=15,
        thickness=20,
        line=dict(color="black", width=0.5),
        label=all_labels,
        color=node_colors
    ),
    link=dict(
        source=sources,
        target=targets,
        value=values,
        color=link_colors,
        customdata=[f"{f:.2f}" for f in fractions],
        hovertemplate='C1 → C2<br>Fraction: %{customdata}<br>Value: %{value}<extra></extra>'
    )
)])

fig.update_layout(
    title_text="Top10 Communities with largest node containment", 
    font_size=12
)
fig.show()        