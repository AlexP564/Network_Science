import igraph as ig
import leidenalg
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import colorsys

def partition_to_dict(graph, partition):
    node_to_comm = {}
    for cid, comm in enumerate(partition):
        for vid in comm:
            node = graph.vs[vid]["name"]
            node_to_comm[node] = cid
    return node_to_comm

def invert_partition(comm_dict):
    inv = {}
    for node, cid in comm_dict.items():
        inv.setdefault(cid, set()).add(node)
    return inv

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

G_mar = ig.Graph.Read_Edgelist('./Dataset/Amazon0312.txt', directed=False)
G_jun = ig.Graph.Read_Edgelist('./Dataset/Amazon0601.txt', directed=False)


if "name" not in G_mar.vs.attributes():
    G_mar.vs["name"] = [str(i) for i in range(G_mar.vcount())]
if "name" not in G_jun.vs.attributes():
    G_jun.vs["name"] = [str(i) for i in range(G_jun.vcount())]

part_mar = leidenalg.find_partition(G_mar, leidenalg.ModularityVertexPartition, seed=42)
part_jun = leidenalg.find_partition(G_jun, leidenalg.ModularityVertexPartition, seed=42)

comm_mar = partition_to_dict(G_mar, part_mar)
comm_jun = partition_to_dict(G_jun, part_jun)

nodes_jun = set(comm_jun.keys())
nodes_mar = set(comm_mar.keys())

# Some numbers
print("Common nodes:", len(nodes_mar & nodes_jun))
print("Only in Mar:", len(nodes_mar - nodes_jun))
print("Only in Jun:", len(nodes_jun - nodes_mar))

print("March #communities:", len(Counter(comm_mar.values())))
print("June #communities:", len(Counter(comm_jun.values())))

C1 = invert_partition(comm_mar)
C2 = invert_partition(comm_jun)

# Reduce number of communities for better vis
MIN_SIZE = 1

C1 = {c:n for c,n in C1.items() if len(n) >= MIN_SIZE}
C2 = {c:n for c,n in C2.items() if len(n) >= MIN_SIZE}

# Create community overlap heatmap data
overlap = np.zeros((len(C1), len(C2)))
for i, c1 in enumerate(C1.values()):
    for j, c2 in enumerate(C2.values()):
        inter = len(c1 & c2)
        overlap[i, j] = inter / min(len(c1), len(c2))

# Heatmap interpretation:
# 0.6	Very stable community
# 0.3	Partial survival
# 0.1	Weak continuation
# 0.0	Death
# Check each row: if a row contains 1 bright dot the community is stable, if there are multiple medium dots the community split up,
# if there are only dark dots the community died. If multiple bright spots in one columns that means a new community formed.
plt.figure(figsize=(10, 8))
sns.heatmap(overlap, cmap="viridis")
plt.title("Leiden Community Similarity (Mar -> Jun)")
plt.xlabel("June communities")
plt.ylabel("March communities")
plt.show()       

# Sankey Flows for TopX communities
sources = []
targets = []
values  = []

NR_COMMS = 10

top_C1_ids = sorted(C1.keys(), key=lambda c: len(C1[c]), reverse=True)[:NR_COMMS]
top_C2_ids = sorted(C2.keys(), key=lambda c: len(C2[c]), reverse=True)[:NR_COMMS]
C1 = {c: C1[c] for c in top_C1_ids}
C2 = {c: C2[c] for c in top_C2_ids}

c1_ids = list(C1.keys())
c2_ids = list(C2.keys())

for i, c1 in enumerate(c1_ids):
    for j, c2 in enumerate(c2_ids):
        overlap = len(C1[c1] & C2[c2])
        if overlap > 0:
            sources.append(i)
            targets.append(len(c1_ids) + j)
            values.append(overlap)

labels = (
    [f"Mar{cid}" for cid in c1_ids] +
    [f"Jun{cid}" for cid in c2_ids]
)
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