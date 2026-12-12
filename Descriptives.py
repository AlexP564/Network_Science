#import snap
import igraph as ig
import numpy as np
import time

path = "Dataset/Amazon0312.txt"
show_print = True
write_to_file = True

def print_out(out:list):
  for o in out:
    print(o)

def write_file(out:list, fn):
  with open(fn, 'w') as f:
    data = '\n'.join(out)
    f.write(data)

if __name__ == '__main__':
  start_t = time.time()
  G = ig.Graph.Read_Edgelist(path, directed=True)

  filename = path.split('/')[1]
  output = []
  
  output.append(f"Nodes: {G.vcount()}")
  output.append(f"Edges: {G.ecount()}")
  output.append(f"Density: {G.density():.10f}")

  in_deg  = G.indegree()
  out_deg = G.outdegree()

  output.append(f"Avg in-degree: {np.mean(in_deg)}")
  output.append(f"Avg out-degree: {np.mean(out_deg)}")

  output.append(f"Max in-degree: {np.max(in_deg)}")
  output.append(f"Max out-degree: {np.max(out_deg)}")

  output.append(f"Min in-degree: {np.min(in_deg)}")
  output.append(f"Min out-degree: {np.min(out_deg)}")

  G_und = G.as_undirected()

  output.append(f"Global clustering coefficient: {G_und.transitivity_undirected()}")

  output.append(f"Average local clustering: {G_und.transitivity_avglocal_undirected()}")

  output.append(f"Number of triangles: {len(G_und.list_triangles())}")

  wcc = G.connected_components(mode="weak")
  output.append(f"Number of Weakly Connected Components: {len(wcc)}")
  output.append(f"Largest Weakly Connected Component size: {max(len(c) for c in wcc)}")

  scc = G.connected_components(mode="strong")

  output.append(f"Number of Strongly Connected Components: {len(scc)}")
  output.append(f"Largest Strongly Connected Component size: {max(len(c) for c in scc)}")

  # fps = G.farthest_points()
  # output.append(f"Farthest points indices: {fps[:2]} with distance: {fps[2]}") # takes longer than diameter
  
  giant = wcc.giant()
  output.append(f"Approx diameter: {giant.diameter()}")

  avg_spl = giant.average_path_length()
  output.append(f"Average shortest path length (giant component): {avg_spl}")

  assort = G_und.assortativity_degree()
  output.append(f"Degree assortativity: {assort}")

  bet = G.betweenness(cutoff=4)  # set cutoff for speed
  output.append(f"Avg betweenness: {np.mean(bet)}")

  # eigenvector centrality
  eig = G_und.eigenvector_centrality()
  output.append(f"Top 5 eigenvector nodes: {sorted(enumerate(eig), key=lambda x: -x[1])[:5]}")

  end_t = time.time()

  if show_print:
    print_out(output)
  if write_to_file:
    write_file(output, f"{filename.split('.')[0]}_descriptives.txt")

  print(f"Script took {end_t - start_t} seconds!")
  

