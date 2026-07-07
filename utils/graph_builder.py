"""
Graph builder utility.
Parses SUMO network XML to extract junction topology and builds
adjacency matrices / edge index tensors for the GNN.
"""

import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch


def parse_sumo_network(net_file: str) -> Tuple[Dict[str, Tuple[float, float]], List[Tuple[str, str]]]:
    """
    Parse a SUMO .net.xml file to extract junction positions and edge connectivity.
    
    Args:
        net_file: Path to SUMO network XML file.
    
    Returns:
        positions: Dict mapping junction_id -> (x, y) coordinates
        edges: List of (from_junction, to_junction) tuples
    """
    tree = ET.parse(net_file)
    root = tree.getroot()

    positions = {}
    edges = []

    # Extract junction positions (only non-internal junctions)
    for junction in root.findall("junction"):
        jid = junction.get("id")
        jtype = junction.get("type")
        # Skip internal junctions (they start with ':')
        if jtype == "internal" or jid.startswith(":"):
            continue
        x = float(junction.get("x", 0))
        y = float(junction.get("y", 0))
        positions[jid] = (x, y)

    # Extract edges (connections between junctions)
    for edge in root.findall("edge"):
        eid = edge.get("id")
        # Skip internal edges
        if eid.startswith(":"):
            continue
        from_j = edge.get("from")
        to_j = edge.get("to")
        if from_j and to_j and from_j in positions and to_j in positions:
            edges.append((from_j, to_j))

    return positions, edges


def build_adjacency_matrix(
    junction_ids: List[str],
    edges: List[Tuple[str, str]],
    bidirectional: bool = True
) -> np.ndarray:
    """
    Build adjacency matrix for the traffic network graph.
    
    Args:
        junction_ids: Ordered list of junction identifiers.
        edges: List of (from, to) junction pairs.
        bidirectional: If True, treats edges as undirected.
    
    Returns:
        Adjacency matrix of shape (num_junctions, num_junctions).
    """
    n = len(junction_ids)
    id_to_idx = {jid: i for i, jid in enumerate(junction_ids)}
    adj = np.zeros((n, n), dtype=np.float32)

    for from_j, to_j in edges:
        if from_j in id_to_idx and to_j in id_to_idx:
            i, j = id_to_idx[from_j], id_to_idx[to_j]
            adj[i, j] = 1.0
            if bidirectional:
                adj[j, i] = 1.0

    return adj


def build_edge_index(
    junction_ids: List[str],
    edges: List[Tuple[str, str]],
    bidirectional: bool = True
) -> torch.Tensor:
    """
    Build edge index tensor in COO format for the GNN.
    
    Args:
        junction_ids: Ordered list of junction identifiers.
        edges: List of (from, to) junction pairs.
        bidirectional: If True, adds reverse edges.
    
    Returns:
        Edge index tensor of shape (2, num_edges).
    """
    id_to_idx = {jid: i for i, jid in enumerate(junction_ids)}
    src, dst = [], []

    for from_j, to_j in edges:
        if from_j in id_to_idx and to_j in id_to_idx:
            i, j = id_to_idx[from_j], id_to_idx[to_j]
            src.append(i)
            dst.append(j)
            if bidirectional:
                src.append(j)
                dst.append(i)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return edge_index


def build_controlled_subgraph(
    net_file: str,
    controlled_ids: List[str]
) -> Tuple[torch.Tensor, np.ndarray, Dict[str, int], Dict[str, Tuple[float, float]]]:
    """
    Build a subgraph containing only the controlled intersections.
    Edges are added between controlled intersections that are
    directly connected (1-hop) in the full network.
    
    Args:
        net_file: Path to SUMO network file.
        controlled_ids: List of junction IDs to include.
    
    Returns:
        edge_index: Edge index tensor (2, E)
        adj_matrix: Adjacency matrix (N, N)
        id_to_idx: Mapping from junction ID to index
        positions: Junction positions
    """
    all_positions, all_edges = parse_sumo_network(net_file)

    # Build full adjacency to find neighbors
    all_junctions = list(all_positions.keys())
    full_adj = build_adjacency_matrix(all_junctions, all_edges)
    full_id_to_idx = {jid: i for i, jid in enumerate(all_junctions)}

    # For controlled subgraph, two controlled nodes are connected
    # if there exists a path of length <= 2 between them in the full graph
    # (i.e., they share a direct edge or are 1-hop neighbors)
    controlled_edges = []
    for i, jid_i in enumerate(controlled_ids):
        for j, jid_j in enumerate(controlled_ids):
            if i >= j:
                continue
            # Check direct connection
            if jid_i in full_id_to_idx and jid_j in full_id_to_idx:
                fi, fj = full_id_to_idx[jid_i], full_id_to_idx[jid_j]
                # Direct connection OR 2-hop connection
                if full_adj[fi, fj] > 0 or np.dot(full_adj[fi], full_adj[:, fj]) > 0:
                    controlled_edges.append((jid_i, jid_j))

    id_to_idx = {jid: i for i, jid in enumerate(controlled_ids)}
    edge_index = build_edge_index(controlled_ids, controlled_edges, bidirectional=True)
    adj_matrix = build_adjacency_matrix(controlled_ids, controlled_edges, bidirectional=True)

    positions = {jid: all_positions.get(jid, (0, 0)) for jid in controlled_ids}

    return edge_index, adj_matrix, id_to_idx, positions


def get_full_network_graph(
    net_file: str
) -> Tuple[torch.Tensor, np.ndarray, List[str], Dict[str, Tuple[float, float]]]:
    """
    Build graph for the entire SUMO network.
    
    Returns:
        edge_index, adj_matrix, junction_ids, positions
    """
    positions, edges = parse_sumo_network(net_file)
    junction_ids = sorted(positions.keys())
    edge_index = build_edge_index(junction_ids, edges)
    adj_matrix = build_adjacency_matrix(junction_ids, edges)
    return edge_index, adj_matrix, junction_ids, positions
