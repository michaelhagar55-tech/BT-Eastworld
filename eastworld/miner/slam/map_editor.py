import os
import pickle
import math


def load_map(path):
    """Load map.pkl from given path."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_map(grid_map, path):
    """Save updated map to given path."""
    with open(path, "wb") as f:
        pickle.dump(grid_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nMap updated and saved as {path}")


def distance_between(grid_map, node_a, node_b):
    """Compute Euclidean distance between two nodes."""
    _, x1, y1, _ = grid_map.nav_nodes[node_a]
    _, x2, y2, _ = grid_map.nav_nodes[node_b]
    return math.hypot(x1 - x2, y1 - y2)


def remove_edge(grid_map, node_a, node_b):
    """Remove edge between two nodes (both directions)."""
    removed = False
    if node_b in grid_map.nav_edges.get(node_a, {}):
        del grid_map.nav_edges[node_a][node_b]
        print(f"Deleted edge {node_a} -> {node_b}")
        removed = True
    if node_a in grid_map.nav_edges.get(node_b, {}):
        del grid_map.nav_edges[node_b][node_a]
        print(f"Deleted edge {node_b} -> {node_a}")
        removed = True
    if not removed:
        print(f"No edge found between {node_a} and {node_b}")


def add_edge(grid_map, node_a, node_b):
    """Add bidirectional edge between two nodes with distance cost."""
    if node_a not in grid_map.nav_nodes or node_b not in grid_map.nav_nodes:
        print(f"Cannot add edge: one or both nodes not found.")
        return
    cost = distance_between(grid_map, node_a, node_b)
    grid_map.nav_edges[node_a][node_b] = cost
    grid_map.nav_edges[node_b][node_a] = cost
    print(f"Added edge {node_a} <-> {node_b} (cost={cost:.1f})")


def change_edge_weight(grid_map, node_a, node_b, new_weight):
    """Change the weight (cost) of an existing edge."""
    if node_b not in grid_map.nav_edges.get(node_a, {}) or node_a not in grid_map.nav_edges.get(node_b, {}):
        print(f"[Error] No existing edge between {node_a} and {node_b}.")
        return
    grid_map.nav_edges[node_a][node_b] = new_weight
    grid_map.nav_edges[node_b][node_a] = new_weight
    print(f"[OK] Updated weight of edge {node_a} <-> {node_b} to {new_weight:.1f}")


def remove_node(grid_map, node_name):
    """Completely remove a node and all its edges."""
    if node_name not in grid_map.nav_nodes:
        print(f"Node {node_name} not found.")
        return

    # Remove edges connected to the node
    for neighbor in list(grid_map.nav_edges.get(node_name, {}).keys()):
        if node_name in grid_map.nav_edges.get(neighbor, {}):
            del grid_map.nav_edges[neighbor][node_name]
        print(f"Removed edge {neighbor} <-> {node_name}")

    # Remove node's edge list and node itself
    grid_map.nav_edges.pop(node_name, None)
    grid_map.nav_nodes.pop(node_name, None)
    print(f"Removed node {node_name} completely.")


# --- Main Execution ---
if __name__ == "__main__":
    map_path = os.path.join("slam_data", "map.pkl")
    grid_map = load_map(map_path)

    # Example operations
    # remove_node(grid_map, "node_5_18")
    # remove_node(grid_map, "node_28_204")
    remove_edge(grid_map, "node_3_14", "node_164_1965")
    remove_edge(grid_map, "node_3_14", "node_1_6")
    # add_edge(grid_map, "node_34_233", "node_29_205")
    # add_edge(grid_map, "node_29_205", "node_33_221")
    # add_edge(grid_map, "node_172_2853", "node_33_221")
    # remove_node(grid_map, "node_161_1774")  # uncomment if you want to remove a node entirely
    # change_edge_weight(grid_map, "node_0_1", "node_3_14", 0.1)

    save_map(grid_map, map_path)
