import igraph as ig
import leidenalg
import matplotlib.cm as cm
import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import random
import math
from collections import Counter
import torch
import pandas as pd
import regex as re
from collections import Counter, defaultdict
from collections import Counter
from itertools import chain
from sentence_transformers import SentenceTransformer, util
import seaborn as sns


# Parses the Amazon Metadata into a list including dictionaries:
def parse_amazon_meta(path):
    data = []
    groups = []
    categories = []

    with open(path, "r", encoding="latin-1") as f:
        entry = {}
        
        for line in f:

            if line.startswith("Id:"):
                if entry:
                    entry["categories"] = list(set(entry["categories"]))
                    data.append(entry)
                entry = {}
                entry["categories"] = []
                entry["similar"] = []
                entry["reviews"] = []
                entry["Id"] = int(line.split(":")[1].strip())

            elif line.startswith("ASIN"):
                entry["ASIN"] = line.split(":")[1].strip()

            elif line.strip().startswith("title"):
                entry["title"] = line.split(":", 1)[1].strip()

            elif line.strip().startswith("group"):
                entry["group"] = line.split(":", 1)[1].strip()
                groups.append(line.split(":", 1)[1].strip())

            elif line.strip().startswith("salesrank"):
                entry["salesrank"] = int(line.split(":", 1)[1].strip())

            elif line.strip().startswith("similar"):
                parts = line.strip().split()
                count = int(parts[1])
                entry["similar"] = parts[2:]

            elif line.strip().startswith("|"):
                # Category line
                extracted_categories = extract_categories(line.strip())
                entry["categories"].append(extracted_categories)
                categories.extend(entry["categories"])

            elif "avg rating" in line:
                m = re.search(r"avg rating:\s*([0-9.]+)", line)
                if m:
                    entry["avg_rating"] = float(m.group(1))

        # Add last entry
        if entry:
            entry["categories"] = list(set(entry["categories"]))
            data.append(entry)
            
    res = list(set(groups))    
    for item in res:
      print(f"Item: '{item}' and Count: {groups.count(item)}")
      
    unique_cats = list(set(categories))
    print(f"Category: {unique_cats}")

    return pd.DataFrame(data)
  
# Extract the Category of a item
def extract_categories(path_string):
  matches = re.findall(r'([^|\[]+)\[\d+\]', path_string)
  cats = [m.strip() for m in matches]
  if len(cats) <= 2: 
    return ""
  
  if cats[2] == "Categories" or cats[2] == "Nonfiction":
    return cats[3]

  return cats[2]
  
# Connect the metadata to the Graph
def connect_metadata_to_graph(metadata, G_ig):
  meta_dict = metadata.set_index("Id").to_dict(orient="index")

  for v in G_ig.vs:
    node_id = v.index
    if node_id in meta_dict:
      m = meta_dict[node_id]
      v["title"] = m.get("title")
      v["group"] = m.get("group")
      v["categories"] = m.get("categories")
      v["avg_rating"] = m.get("avg_rating")
      v["ASIN"] = m.get("ASIN")
      v["similar"] = m.get("similar")
    else:
      v["group"] = None
      v["title"] = None
      
# Calculate a score of the Similarity of Nodes inside of a Community
def calculate_similarity_score(nodes, G_ig):

    node_asins = {G_ig.vs[n]["ASIN"]: n for n in nodes if G_ig.vs[n]["ASIN"]}
    asins_in_community = set(node_asins.keys())

    total_links = 0
    for n in nodes:
        node = G_ig.vs[n]
        if "similar" in node.attributes() and node["similar"]:
            inside_links = len(set(node["similar"]) & asins_in_community)
            total_links += inside_links

    return total_links

# After the communitiy detection, classify the communties by the metadata 
def classifiy_communities(communities, G_ig, graph_desc):
  community_summary = {}

  node_to_cid = {}
  for ccid, ns in enumerate(communities):
    for nn in ns:
        node_to_cid[nn] = ccid

  for cid in range(len(communities)):
    if cid % 10 == 0:
      print(f"Community: {cid}/{len(communities)}")
    nodes = communities[cid]
    
    groups = [G_ig.vs[n]["group"] for n in nodes if G_ig.vs[n]["group"]]
    ratings = [G_ig.vs[n]["avg_rating"] for n in nodes if G_ig.vs[n]["avg_rating"]]
    titles = [G_ig.vs[n]["title"] for n in nodes if G_ig.vs[n]["title"]]
    categories = [
      tuple(G_ig.vs[n]["categories"])
      for n in nodes if G_ig.vs[n]["categories"]
    ]
    similarity_score = calculate_similarity_score(nodes, G_ig)

    node_set = set(nodes)
    # New metric (number of communities connected to)
    connected_comms = set()
    for e in G_ig.es:
        if (e.source in node_set) ^ (e.target in node_set):
            other = e.target if e.source in node_set else e.source
            connected_comms.add(node_to_cid[other])

    distinct_external_comms = len(connected_comms)

    summary = {
        "size": len(nodes),
        "distinct_external_communities": distinct_external_comms,
        "similarity_score": similarity_score,
        "top_group": Counter(groups).most_common(3),
        "avg_rating": sum(ratings)/len(ratings) if ratings else None,
        "example_titles": titles[:5],
        "categories": Counter(categories).most_common(16),
    }
    community_summary[cid] = summary

  for cid in range(0, 10):
      print(f"\nCommunity {cid}")
      print(community_summary[cid])
      
  # Find the community with the maximum size
  largest_cid = max(community_summary, key=lambda cid: community_summary[cid]["size"])

  print("\n=== Largest Community ===")
  print(f"Community {largest_cid}")
  print(community_summary[largest_cid])
      
  plot_communities_data(community_summary, graph_desc)
  
  return community_summary
      
# Plot the community data
def plot_communities_data(community_summary, graph_desc):
  sizes = []
  groups = []

  for cid, info in community_summary.items():
      sizes.append(info["size"])
      g = info["top_group"][0][0] if info["top_group"] else "Unknown"
      groups.append(g)

  # Assign a color per group
  max_size = max(sizes)
  normalized_sizes = [s / max_size for s in sizes]
  color_map = ig.GradientPalette("blue", "red", n=100)
  colors = [color_map[int(s * 99)] for s in normalized_sizes]

  plt.figure(figsize=(12, 6))
  plt.scatter(range(len(sizes)), sizes, c=colors)
  plt.xlabel("Community ID")
  plt.ylabel("Community Size")
  plt.title("Community Sizes colored by Top Category")
  plt.colorbar(label="Category index")
  plt.savefig(f"./Images/community_size_{graph_desc}.png")
      
# Plot the Communities in a Graph  
def plot_communities(communities, graph_desc):
    print("Building community graph in igraph...")

    G_ig_communities = communities.cluster_graph()

    layout = G_ig_communities.layout_kamada_kawai(maxiter=1_000_000)

    sizes = [len(c) for c in communities]

    n_comms = len(communities)
    palette = ig.drawing.colors.ClusterColoringPalette(n_comms)

    colors = [palette[i] for i in range(n_comms)]

    ig.plot(
        G_ig_communities,
        layout=layout,
        vertex_size=[s ** 0.4 for s in sizes],
        vertex_color=colors,
        edge_width=0.5,
        bbox=(4000, 4000),
        margin=40,
        target=f"./Images/community_graph_{graph_desc}.png",
    )

    print(f"Saved plot to ./Images/community_graph_{graph_desc}.png")
    
def get_cosine_sim(c1_counts, c2_counts):
    # Convert list of tuples back to dict for easier lookup
    dict1 = dict(c1_counts)
    dict2 = dict(c2_counts)
    
    # Get all unique categories across both communities
    all_keys = set(dict1.keys()).union(set(dict2.keys()))
    
    dot_product = sum(dict1.get(k, 0) * dict2.get(k, 0) for k in all_keys)
    mag1 = math.sqrt(sum(v**2 for v in dict1.values()))
    mag2 = math.sqrt(sum(v**2 for v in dict2.values()))
    
    if not mag1 or not mag2:
        return 0
    return dot_product / (mag1 * mag2)

def compare_by_categories(csum_0312, csum_0601, threshold=0.6):
    
    results = []
    for cid_old, data_old in csum_0312.items():
        old_cats = data_old.get('categories', [])
        old_size = data_old.get('size', 0)
        
        best_match, best_score = None, 0
        for cid_new, data_new in csum_0601.items():
            score = get_cosine_sim(old_cats, data_new.get('categories', []))
            
            new_size = data_new.get('size', 0)
            if old_size > 0 and new_size > 0:
                log_ratio = abs(math.log10(old_size) - math.log10(new_size))
                is_size_similar = log_ratio < 0.15  # Adjust this '0.15' to be stricter or looser
            else:
                is_size_similar = False
            
            if score > best_score and is_size_similar:
                best_score, best_match = score, cid_new
                
        check = best_match if best_match else 0
        print(f"1: {cid_old} | {check}")
        
        results.append({
            "Old_ID": cid_old,
            "Old_Size": old_size,
            "Similarity": best_score,
            "New_Size": csum_0601[best_match]['size'] if best_match else 0,
            "Status": "Stable" if best_score >= threshold else "Dissolved/Changed"
        })
        
    df = pd.DataFrame(results)
    
    matched_count = len(df[df["Status"] == "Stable"])

    # 2. Get the total number of old communities
    total_communities = len(df)

    # 3. Calculate percentage
    percent_matched = (matched_count / total_communities) * 100

    print("-" * 40)
    print(f"NETWORK EVOLUTION SUMMARY")
    print("-" * 40)
    print(f"Total Old Communities:   {total_communities}")
    print(f"Communities Matched:     {matched_count}")
    print(f"Percentage Matched:      {percent_matched:.2f}%")
    print("-" * 40)
    
    return df

def plot_similarity_heatmap(df):
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="Similarity", hue="Status", kde=True, bins=30, palette="viridis")
    plt.title("Distribution of Community Similarity (March vs June)")
    plt.xlabel("Category Cosine Similarity")
    plt.ylabel("Number of Communities")
    plt.axvline(0.6, color='red', linestyle='--', label='Threshold')
    plt.legend()
    plt.savefig(f"./Images/cc_community_heatmap.png")
    plt.show()
    
def plot_size_vs_stability(df):
    plt.figure(figsize=(12, 7))
    sns.scatterplot(data=df, x="Old_Size", y="Similarity", hue="Status", size="Size", 
                    sizes=(20, 500), alpha=0.6, palette={"Stable": "dodgerblue", "Dissolved/Changed": "orange"})
    
    plt.xscale('log') # Use log scale because community sizes usually vary wildly
    plt.title("Community Stability vs. Size")
    plt.xlabel("Community Size (Log Scale)")
    plt.ylabel("Category Similarity Score")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.savefig(f"./Images/cc_community_size_stability.png")
    plt.show()
    
def plot_growth_analysis(df):
    matched = df[df["Status"] == "Stable"].copy()
    matched["Size_Change"] = matched["New_Size"] - matched["Old_Size"]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=matched.sort_values("Size_Change").tail(20), 
                x="Old_ID", y="Size_Change", palette="RdYlGn")
    plt.title("Top 20 Communities by Growth (Matched Pairs)")
    plt.xticks(rotation=45)
    plt.ylabel("Change in Number of Nodes")
    plt.savefig(f"./Images/cc_community_growth_analysis.png")
    plt.show()
      

if __name__ == "__main__":
  
  print("Loading graph details ...")
  metadata = parse_amazon_meta("./Dataset/amazon-meta.txt")
  print(metadata.head())

  # Directed graph (each unordered pair of nodes is saved once): Amazon0601.txt 
  # Amazon product co-purchaisng network from June 01 2003
  # Nodes: 403394 Edges: 3387388
  # FromNodeId	ToNodeId
  amazon_data_0601 = './Dataset/Amazon0601.txt'

  print("Loading graph into igraph...")
  graph_0601 = ig.Graph.Read_Edgelist(amazon_data_0601, directed=False)
  print(f" > igraph Nodes: {graph_0601.vcount()}")
  print(f" > igraph Edges: {graph_0601.ecount()}")
  print(f"Number of disconnected components: {len(graph_0601.decompose())}")

  connect_metadata_to_graph(metadata, graph_0601)

  print("Running LeidenAlg community detection in igraph...")
  partition_0601 = leidenalg.find_partition(graph_0601, leidenalg.ModularityVertexPartition, seed=42)

  memberships_0601 = partition_0601.membership
  communities_0601 = Counter(memberships_0601)

  print(f" > Found {len(communities_0601)} communities.")
  q_score_0601 = partition_0601.modularity
  print(f" > Modularity (Q): {q_score_0601:.4f}")

  community_summary_0601 = classifiy_communities(partition_0601, graph_0601, "0601")

  plot_communities(partition_0601, "0601")
  
  print("Current Findings: \n > Bigger Communities -> higher similarity score: Means Similar Items are present in a Community, " +
        "but for smaller Communities similiarty ~0: Specific Buying Behaviour? Just by what you need?\n " + 
        "Categories do not give much information about the Communities -> classification into one Category. In smaller Communities this is possible, but still not specific\n")
  
  # =================================================================
  
  amazon_data_0312 = './Dataset/Amazon0312.txt'
  
  print("Loading graph into igraph...")
  graph_0312 = ig.Graph.Read_Edgelist(amazon_data_0312, directed=False)
  print(f" > igraph Nodes: {graph_0312.vcount()}")
  print(f" > igraph Edges: {graph_0312.ecount()}")
  print(f"Number of disconnected components: {len(graph_0312.decompose())}")

  connect_metadata_to_graph(metadata, graph_0312)

  print("Running Louvain community detection in igraph...")
  partition_0312 = leidenalg.find_partition(graph_0312, leidenalg.ModularityVertexPartition, seed=42)

  memberships_0312 = partition_0312.membership
  communities_0312 = Counter(memberships_0312)

  print(f" > Found {len(communities_0312)} communities.")
  q_score_0312 = partition_0312.modularity
  print(f" > Modularity (Q): {q_score_0312:.4f}")
  

  community_summary_0312 = classifiy_communities(partition_0312, graph_0312, "0312")

  plot_communities(partition_0312, "0312")
  
  # =================================================================
  
  df = compare_by_categories(community_summary_0312, community_summary_0601)
  plot_similarity_heatmap(df)
  plot_size_vs_stability(df)
  plot_growth_analysis(df)
