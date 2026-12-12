import igraph as ig
import leidenalg
from collections import Counter
import matplotlib.pyplot as plt


    

def main():
    network_path = './Dataset/Amazon0601.txt'
    G = ig.Graph.Read_Edgelist(network_path, directed=False)
    partition = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition, seed=42)

    memberships = partition.membership
    communities = Counter(memberships)
    print(f"Nr of communities: {len(communities)}")

    plotHistogram(communities)
    sorted_communities_desc = sorted(communities.items(), key=lambda x: x[1], reverse=True)
    print("Top 10 largest communities:")
    for comm, size in sorted_communities_desc[:10]:
        print(f"Community {comm}: {size} nodes")

    sorted_communities_asc = sorted(communities.items(), key=lambda x: x[1])
    print("Top 10 smallest communities:")
    for comm, size in sorted_communities_asc[:10]:
        print(f"Community {comm}: {size} nodes")

    plotCommunities(sorted_communities_desc, memberships, G, False)
    plotCommunities(sorted_communities_asc, memberships, G, True)


def plotCommunities(communities: Counter, memberships: list, G:any, smallest: bool) -> None:
    if smallest:
        target = "./Images/Top10_smallest_communities.png"
        comms = [c[0] for c in communities[:10]]
    else: 
        target = "./Images/large_communities.png"
        top10 = communities[:10]
        filtered_communities =  [c for c in communities if c not in top10]
        comms = [c[0] for c in filtered_communities[:10]]


    selected_nodes = [n for n, c in enumerate(memberships) if c in comms]
    sub = G.subgraph(selected_nodes)

    sub_colors = []
    palette = ig.drawing.colors.ClusterColoringPalette(len(comms))
    comm_to_color = {comm: palette[i] for i, comm in enumerate(comms)}
    for v in sub.vs:
        orig_index = selected_nodes[v.index]
        comm = memberships[orig_index]
        sub_colors.append(comm_to_color[comm])
    sub.vs["color"] = sub_colors

    if smallest:
        layout = sub.layout("kk")
    else:
        layout = sub.layout("lgl")
    ig.plot(
        sub,
        layout=layout,
        vertex_size=10,
        vertex_color=sub_colors,
        edge_width=0.5, target=target, bbox=(800, 800), margin=40
    )

    print(f"Saved network plot → {target}")


def plotHistogram(communities: Counter) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(
        communities.values(),
        bins=range(1, max(communities.values()) + 2),
        edgecolor="black"
    )
    plt.xlabel("Community size")
    plt.ylabel("Number of communities")
    plt.title("Histogram of Leiden Community Sizes")
    plt.tight_layout()

    # Save to file
    output_path = "./Images/community_histogram.png"
    plt.savefig(output_path, dpi=300)
    plt.close()
    
if __name__ == "__main__":
    main()