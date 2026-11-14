import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import warnings
import os
import json
from collections import Counter
from pathlib import Path

from src.pipeline import load

warnings.filterwarnings('ignore')

# Set plotting backend
plt.switch_backend('Agg')

# Output directory
project_root = Path(__file__).resolve().parent
data_dir = project_root / "data"
output_dir = data_dir / "reports" / "legacy_sna"
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("SOCIAL NETWORK ANALYSIS - Moltbook Dataset")
print("=" * 60)

# ==============================================================================
# 1. 資料讀取
# ==============================================================================
print("\n[1] Loading Data...")

agents_df = load.load_agents(data_dir)
social_df = load.load_social_graph(data_dir)
reply_df = load.load_reply_graph(data_dir)

print(f"    Agents: {len(agents_df):,} entries")
print(f"    Social Graph: {len(social_df):,} edges")
print(f"    Reply Graph: {len(reply_df):,} edges")

# Create agent name lookup
agent_names = pd.DataFrame(agents_df[['id', 'name', 'karma']].dropna(subset=['name']))
agent_dict = dict(zip(agent_names['id'], agent_names['name']))

def get_name(node_id):
    return agent_dict.get(node_id, str(node_id)[:8])

# ==============================================================================
# 2. 網路建構
# ==============================================================================
print("\n[2] Building Networks...")

# Social Graph (undirected, weighted)
G_social = nx.from_pandas_edgelist(social_df, 'from', 'to', edge_attr='interactions')
print(f"    Social Graph: {G_social.number_of_nodes():,} nodes, {G_social.number_of_edges():,} edges")

# Reply Graph (directed)
G_reply = nx.from_pandas_edgelist(reply_df, 'from', 'to', edge_attr='replies', create_using=nx.DiGraph())
print(f"    Reply Graph: {G_reply.number_of_nodes():,} nodes, {G_reply.number_of_edges():,} edges")

# ==============================================================================
# 3. 基本網路統計 - Social Graph
# ==============================================================================
print("\n[3] Basic Network Statistics...")

n_nodes = G_social.number_of_nodes()
n_edges = G_social.number_of_edges()
avg_degree = sum(dict(G_social.degree()).values()) / n_nodes
density = nx.density(G_social)

degrees = dict(G_social.degree())
degree_values = sorted(degrees.values(), reverse=True)

print(f"    Nodes: {n_nodes:,}")
print(f"    Edges: {n_edges:,}")
print(f"    Avg Degree: {avg_degree:.2f}")
print(f"    Density: {density:.6f}")
print(f"    Max Degree: {max(degree_values)}")
print(f"    Median Degree: {np.median(degree_values):.0f}")

# Degree Distribution Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(degree_values, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
ax.set_xlabel('Degree', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Degree Distribution - Social Graph', fontsize=14)
ax.set_yscale('log')
plt.tight_layout()
plt.savefig(f"{output_dir}/degree_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved: degree_distribution.png")

# ==============================================================================
# 4. Centrality 分析
# ==============================================================================
print("\n[4] Centrality Analysis...")

# Degree Centrality
degree_centrality = nx.degree_centrality(G_social)
top_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)

print("    Computing Betweenness Centrality (sampling k=500)...")
betweenness_centrality = nx.betweenness_centrality(G_social, k=min(500, n_nodes))

# PageRank
print("    Computing PageRank...")
pagerank = nx.pagerank(G_social, alpha=0.85)

print("    Top 10 by Degree Centrality:")
for i, (agent, dc) in enumerate(top_degree[:10]):
    print(f"      {i+1}. {get_name(agent)}: {dc:.4f}")

# Centrality Visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 6))

top_n = 10
agents_list = [get_name(x[0]) for x in top_degree[:top_n]]
dc_vals = [x[1] for x in top_degree[:top_n]]
bc_vals = [betweenness_centrality.get(x[0], 0) for x in top_degree[:top_n]]
pr_vals = [pagerank.get(x[0], 0) for x in top_degree[:top_n]]

axes[0].barh(agents_list[::-1], dc_vals[::-1], color='steelblue')
axes[0].set_xlabel('Degree Centrality')
axes[0].set_title('Top 10 - Degree Centrality')

axes[1].barh(agents_list[::-1], bc_vals[::-1], color='coral')
axes[1].set_xlabel('Betweenness Centrality')
axes[1].set_title('Top 10 - Betweenness Centrality')

axes[2].barh(agents_list[::-1], pr_vals[::-1], color='seagreen')
axes[2].set_xlabel('PageRank')
axes[2].set_title('Top 10 - PageRank')

plt.tight_layout()
plt.savefig(f"{output_dir}/top_agents_centrality.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved: top_agents_centrality.png")

# ==============================================================================
# 5. 社群偵測
# ==============================================================================
print("\n[5] Community Detection (Louvain)...")

communities = nx.community.louvain_communities(G_social, weight='weight', seed=42)

n_communities = len(communities)
community_sizes = sorted([len(c) for c in communities], reverse=True)

print(f"    Communities Found: {n_communities}")
print(f"    Largest Community: {community_sizes[0]} nodes")
print(f"    Smallest Community: {community_sizes[-1]} nodes")
print(f"    Avg Community Size: {np.mean(community_sizes):.1f}")

print("    Top 10 Communities:")
for i, size in enumerate(community_sizes[:10]):
    print(f"      Community {i+1}: {size} nodes")

# Community Size Distribution
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(community_sizes, bins=30, edgecolor='black', alpha=0.7, color='mediumpurple')
ax.set_xlabel('Community Size', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Community Size Distribution', fontsize=14)
ax.set_yscale('log')
plt.tight_layout()
plt.savefig(f"{output_dir}/community_size_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved: community_size_distribution.png")

# ==============================================================================
# 6. 有向網路分析 - Reply Graph
# ==============================================================================
print("\n[6] Directed Network Analysis - Reply Graph...")

n_nodes_reply = G_reply.number_of_nodes()
n_edges_reply = G_reply.number_of_edges()

print(f"    Nodes: {n_nodes_reply:,}")
print(f"    Edges: {n_edges_reply:,}")

in_degree = dict(G_reply.in_degree())
out_degree = dict(G_reply.out_degree())

top_receivers = sorted(in_degree.items(), key=lambda x: x[1], reverse=True)[:10]
top_senders = sorted(out_degree.items(), key=lambda x: x[1], reverse=True)[:10]

print("    Top 10 Message Receivers (In-Degree):")
for i, (node, deg) in enumerate(top_receivers):
    print(f"      {i+1}. {get_name(node)}: {deg} replies")

print("    Top 10 Message Senders (Out-Degree):")
for i, (node, deg) in enumerate(top_senders):
    print(f"      {i+1}. {get_name(node)}: {deg} replies")

# Reply Network Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

receivers = [get_name(x[0]) for x in top_receivers]
in_vals = [x[1] for x in top_receivers]
senders = [get_name(x[0]) for x in top_senders]
out_vals = [x[1] for x in top_senders]

axes[0].barh(receivers[::-1], in_vals[::-1], color='indianred')
axes[0].set_xlabel('In-Degree (Replies Received)')
axes[0].set_title('Top 10 - Message Receivers')

axes[1].barh(senders[::-1], out_vals[::-1], color='teal')
axes[1].set_xlabel('Out-Degree (Replies Sent)')
axes[1].set_title('Top 10 - Message Senders')

plt.tight_layout()
plt.savefig(f"{output_dir}/reply_network.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved: reply_network.png")

# ==============================================================================
# 7. Agent 角色分類
# ==============================================================================
print("\n[7] Agent Role Classification...")

degree_percentiles = np.percentile(list(degrees.values()), [25, 50, 75, 90, 95, 99])
print(f"    25th percentile: {degree_percentiles[0]:.0f}")
print(f"    50th percentile: {degree_percentiles[1]:.0f}")
print(f"    75th percentile: {degree_percentiles[2]:.0f}")
print(f"    90th percentile: {degree_percentiles[3]:.0f}")
print(f"    95th percentile: {degree_percentiles[4]:.0f}")
print(f"    99th percentile: {degree_percentiles[5]:.0f}")

def classify_role(deg):
    if deg >= degree_percentiles[4]:
        return 'Super Connector'
    elif deg >= degree_percentiles[2]:
        return 'Core Node'
    elif deg >= degree_percentiles[0]:
        return 'Active Node'
    else:
        return 'Peripheral Node'

role_counts = Counter([classify_role(d) for d in degrees.values()])

print("\n    Role Distribution:")
for role, count in sorted(role_counts.items(), key=lambda x: -x[1]):
    print(f"      {role}: {count:,} ({count/n_nodes*100:.1f}%)")

# Role Distribution Pie Chart
fig, ax = plt.subplots(figsize=(8, 8))
labels = list(role_counts.keys())
sizes = list(role_counts.values())
colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']

wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors[:len(labels)],
                              autopct='%1.1f%%', startangle=90)
ax.set_title('Agent Role Distribution', fontsize=14)
plt.tight_layout()
plt.savefig(f"{output_dir}/agent_role_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved: agent_role_distribution.png")

# ==============================================================================
# 8. 核心網路視覺化
# ==============================================================================
print("\n[8] Core Network Visualization...")

# Top 150 nodes to capture modular community structure better
num_nodes_to_plot = 150
top_nodes = [x[0] for x in top_degree[:num_nodes_to_plot]]
subgraph = G_social.subgraph(top_nodes)

# Load Leiden community assignments for coloring nodes
assignments_path = project_root / "data" / "processed" / "community_assignments.csv"
assignments_df = pd.read_csv(assignments_path)
assignments_df["node_id"] = assignments_df["node_id"].astype(str)
leiden_dict = dict(zip(assignments_df["node_id"], assignments_df["community_leiden"]))

# Map Leiden community IDs (1-indexed) to colors
# Top 5 communities get colored, others get light gray matching the legend's "Others"
cmap_network = plt.cm.tab20
node_colors = []
for n in subgraph.nodes():
    comm_id = leiden_dict.get(str(n), 1)
    if comm_id <= 5:
        node_colors.append(cmap_network((comm_id - 1) % 20))
    else:
        node_colors.append('#e0e0e0')

# Compute layout - using a smaller k (e.g., 0.35) and more iterations for community separation
pos = nx.spring_layout(subgraph, k=0.35, iterations=150, seed=42)

fig, ax = plt.subplots(figsize=(15, 13))

# Separate intra-community and inter-community edges for visual clarity
intra_edges = []
inter_edges = []
for u, v in subgraph.edges():
    u_comm = leiden_dict.get(str(u), 1)
    v_comm = leiden_dict.get(str(v), 1)
    if u_comm == v_comm:
        intra_edges.append((u, v))
    else:
        inter_edges.append((u, v))

# Draw inter-community edges very faintly to avoid "hairball" clutter
nx.draw_networkx_edges(subgraph, pos, edgelist=inter_edges, ax=ax, alpha=0.05, edge_color='#dddddd', width=0.5)

# Draw intra-community edges darker to emphasize community structure
nx.draw_networkx_edges(subgraph, pos, edgelist=intra_edges, ax=ax, alpha=0.38, edge_color='#777777', width=0.7)

# Make node sizes proportional to their degree in the subgraph for visual hierarchy
node_sizes = [25 + subgraph.degree(n) * 4 for n in subgraph.nodes()]

# Draw nodes with black borders to make them pop
nx.draw_networkx_nodes(
    subgraph,
    pos,
    ax=ax,
    node_color=node_colors,
    node_size=node_sizes,
    edgecolors='black',
    linewidths=0.5,
    alpha=0.9
)

# Label only the top 12 most central nodes to avoid label collision/overlap
top_labels = [x[0] for x in top_degree[:12]]
labels = {n: get_name(n) for n in subgraph.nodes() if n in top_labels}

# Shift label positions slightly upward in y-coordinate so they don't sit directly on top of nodes
pos_labels = {node: (coords[0], coords[1] + 0.035) for node, coords in pos.items()}

# Add text labels with bold weight, small size, and a semi-transparent white background box
nx.draw_networkx_labels(
    subgraph,
    pos_labels,
    labels,
    ax=ax,
    font_size=9,
    font_weight='bold',
    font_family='sans-serif',
    bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, boxstyle='round,pad=0.18')
)

# Load Leiden community summary to build a precise English legend
summary_path = project_root / "data" / "processed" / "community_summary.csv"
summary_df = pd.read_csv(summary_path)

# Add custom legend for the top 5 largest Leiden communities in English
import matplotlib.patches as mpatches
legend_handles = []
for idx, row in summary_df.head(5).iterrows():
    comm_id = int(row["community"])
    size = int(row["size"])
    rep_name = str(row["top_node"])
    size_pct = size / n_nodes * 100
    color = cmap_network((comm_id - 1) % 20)
    label = f"Community {comm_id} ({rep_name}): {size:,} nodes ({size_pct:.1f}%)"
    legend_handles.append(mpatches.Patch(color=color, label=label))

# Add "Others" handle
other_nodes_count = sum(summary_df.loc[5:, "size"])
other_pct = other_nodes_count / n_nodes * 100
legend_handles.append(mpatches.Patch(color='#e0e0e0', label=f"Others: {other_nodes_count:,} nodes ({other_pct:.1f}%)"))

ax.legend(
    handles=legend_handles,
    loc='lower right',
    title='Leiden Communities (by Size)',
    frameon=True,
    facecolor='white',
    framealpha=0.9,
    fontsize=9.5,
    title_fontsize=10.5
)

ax.set_title(f'Core Network (Top {num_nodes_to_plot} Agents) - Colored by Community', fontsize=22, fontweight='bold', pad=20)
ax.axis('off')
plt.tight_layout()
plt.savefig(f"{output_dir}/core_network_graph.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"    Saved: core_network_graph.png")

# ==============================================================================
# 9. 總結報告
# ==============================================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

summary = f"""
=========================
   SOCIAL NETWORK ANALYSIS SUMMARY
=========================

--- Social Graph ---
Nodes: {n_nodes:,}
Edges: {n_edges:,}
Avg Degree: {avg_degree:.2f}
Density: {density:.6f}
Communities: {n_communities}

--- Top 5 Central Agents ---
"""
for i, (agent, dc) in enumerate(top_degree[:5]):
    summary += f"{i+1}. {get_name(agent)} (DC: {dc:.4f})\n"

summary += f"""
--- Reply Graph ---
Nodes: {n_nodes_reply:,}
Edges: {n_edges_reply:,}

--- Agent Roles ---
"""
for role, count in sorted(role_counts.items(), key=lambda x: -x[1]):
    summary += f"{role}: {count:,} ({count/n_nodes*100:.1f}%)\n"

summary += "\n=========================\n"

print(summary)

# Save summary
with open(f"{output_dir}/sna_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)

print(f"Summary saved to: {output_dir}/sna_summary.txt")

# ==============================================================================
# 10. 列出輸出檔案
# ==============================================================================
print("\n" + "=" * 60)
print("OUTPUT FILES")
print("=" * 60)

output_files = [f for f in os.listdir(output_dir) if f.endswith('.png') or f.endswith('.txt')]
for f in sorted(output_files):
    filepath = os.path.join(output_dir, f)
    size = os.path.getsize(filepath) / 1024
    print(f"  {f} ({size:.1f} KB)")

print("\nAnalysis Complete!")
