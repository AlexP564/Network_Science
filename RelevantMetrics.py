import os
import igraph as ig
from igraph import Graph
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import powerlaw
import time
import math
import networkx as nx
import numpy as np
import random
from multiprocessing import Pool, cpu_count

FILEPATH = "Dataset/Amazon0312.txt"
dataset_name = os.path.splitext(os.path.basename(FILEPATH))[0]
OUTPUT = f"RelevantMetricsData1_{dataset_name}.txt"
start_t = time.time()
G = nx.read_edgelist(FILEPATH, create_using=nx.DiGraph)
N = G.number_of_nodes()
E = G.number_of_edges()
print(f"Loaded: {N} nodes, {E} edges")

nodes_list = list(range(N))

def closeness_for_node(node):
    sp_lengths = nx.single_source_shortest_path_length(G, node)
    n = len(G) - 1
    total_dist = sum(sp_lengths.values())
    if total_dist > 0:
        return node, n / total_dist
    else:
        return node, 0.0

show_print = True
write_to_file = True

def print_out(out:list):
  for o in out:
    print(o)

def write_file(out:list, fn):
  with open(fn, 'w') as f:
    data = '\n'.join(out)
    f.write(data)

output = []

avg_degree = 2 * E / N
density = nx.density(G)

wcc = list(nx.weakly_connected_components(G))
scc = list(nx.strongly_connected_components(G))

L_wcc = max(len(c) for c in wcc)
L_scc = max(len(c) for c in scc)
output.append(f"\n=== Density ===\n{density}\n")
output.append(f"\n=== Average Degree ===\n{avg_degree}\n")
output.append(f"\n=== Number of Weakly Connected Components ===\n{len(wcc)}\n")
output.append(f"\n=== Number of Strongly Connected Components ===\n{len(scc)}\n")
output.append(f"\n=== Size of Largest WCC ===\n{L_wcc}\n")
output.append(f"\n=== Size of Largest SCC ===\n{L_scc}\n")


degrees = [d for n, d in G.degree()]

plt.figure(figsize=(8,5))
plt.hist(degrees, bins=100)
plt.yscale("log")
plt.xlabel("Degree")
plt.ylabel("Frequency")
plt.title("Degree Distribution")
plt.savefig(f"Images/Degree_Distribution_{dataset_name}.png")

plt.figure(figsize=(8,5))
hist, bins = np.histogram(degrees, bins=100)
plt.loglog(bins[:-1], hist, 'o')
plt.title("Log-Log Degree Distribution")
plt.savefig(f"Images/Log-Log_Degree_Distribution_{dataset_name}.png")

    
fit = powerlaw.Fit(degrees)

output.append(f"\n=== Power law Alpha ===\n{fit.alpha}\n")
output.append(f"\n=== Power law Xmin ===\n{fit.xmin}\n")

pagerank = nx.pagerank(G, alpha=0.85)
top_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:10]

output.append("\n=== PageRank ===\n")
for node, score in top_pr:
    output.append(f"Node {node}: {score:.6f}\n")

Gu = G.to_undirected()

global_clustering = nx.average_clustering(Gu)
assortativity = nx.degree_assortativity_coefficient(Gu)

output.append(f"\n=== Global Clustering ===\n{global_clustering}\n")
output.append(f"\n=== Assortativity ===\n{assortativity}\n")

nodes = list(G.nodes())
targets = nodes 

edges = []
with open(FILEPATH, 'r') as f:
    for line in f:
        u, v = map(int, line.strip().split())
        edges.append((u, v))
    
g = Graph(edges=edges, directed=False)


print("Starting Closeness.\n")
closeness_scores = g.closeness(mode="ALL", cutoff=5)
print("Closeness done.\n")
    
close_centrality = {i: score for i, score in enumerate(closeness_scores)}

top_close = sorted(close_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
output.append("\n=== Closeness centrality ===\n")
for node, score in top_close:
    output.append(f"Node {node}: {score:.6f}\n")

#Eigenvector
eig_centrality = nx.eigenvector_centrality(G, max_iter=1000)
top_eig = sorted(eig_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
output.append("\n=== Eigenvector centrality ===\n")
for node, score in top_eig:
    output.append(f"Node {node}: {score:.6f}\n")

#Betweenness
print("Starting Betweenness.\n")
bet_scores = g.betweenness(cutoff=4)
print("Betweenness done.\n")

bet_centrality = {i: score for i, score in enumerate(bet_scores)}

top_bet = sorted(bet_centrality.items(), key=lambda x: x[1], reverse=True)[:10]

output.append("\n=== Betweenness centrality ===\n")
for node, score in top_bet:
    output.append(f"Node {node}: {score:.6f}\n")

end_t = time.time()

if show_print:
    print_out(output)
    if write_to_file:
        write_file(output, OUTPUT)

print(f"Script took {end_t - start_t} seconds!")
    