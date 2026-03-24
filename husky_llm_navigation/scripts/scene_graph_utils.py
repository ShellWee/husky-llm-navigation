#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scene Graph utilities for loading, querying, and coordinate transforms.
"""

import json
import math
from collections import defaultdict


def load_scene_graph(path):
    """Load scene graph JSON and return structured data."""
    with open(path, 'r') as f:
        data = json.load(f)

    nodes = {n['id']: n for n in data.get('nodes', [])}
    edges = data.get('edges', [])

    # Build adjacency list for quick neighbor lookup
    adjacency = defaultdict(list)
    for edge in edges:
        src = edge['source_id']
        tgt = edge['target_id']
        adjacency[src].append(edge)
        adjacency[tgt].append(edge)

    return {'nodes': nodes, 'edges': edges, 'adjacency': adjacency}


def find_node_by_element_id(graph, element_id):
    """Find a node by its element_id (integer)."""
    element_id = int(element_id)
    for node in graph['nodes'].values():
        if node.get('element_id') == element_id:
            return node
    return None


def find_nodes_by_tag(graph, tag):
    """Find all nodes matching a given object_tag (case-insensitive)."""
    tag_lower = tag.lower()
    return [n for n in graph['nodes'].values()
            if n.get('object_tag', '').lower() == tag_lower]


def find_node_by_keyword(graph, keyword):
    """Fuzzy search: find nodes whose object_tag or caption contains keyword."""
    kw = keyword.lower()
    results = []
    for n in graph['nodes'].values():
        tag = n.get('object_tag', '').lower()
        caption = n.get('caption', '').lower()
        eid = str(n.get('element_id', ''))
        if kw in tag or kw in caption or kw == eid:
            results.append(n)
    return results


def extract_subgraph(graph, node_id, max_depth=1):
    """
    Extract a subgraph around a target node.
    Returns the target node, neighbor nodes, and connecting edges.
    """
    visited_nodes = set()
    collected_edges = []
    queue = [(node_id, 0)]
    visited_nodes.add(node_id)

    while queue:
        current_id, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        for edge in graph['adjacency'].get(current_id, []):
            collected_edges.append(edge)
            neighbor_id = (edge['target_id']
                           if edge['source_id'] == current_id
                           else edge['source_id'])
            if neighbor_id not in visited_nodes:
                visited_nodes.add(neighbor_id)
                queue.append((neighbor_id, depth + 1))

    # Deduplicate edges
    seen_edges = set()
    unique_edges = []
    for e in collected_edges:
        key = (e['source_id'], e['target_id'])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    sub_nodes = {nid: graph['nodes'][nid]
                 for nid in visited_nodes if nid in graph['nodes']}

    return {'nodes': sub_nodes, 'edges': unique_edges}


def subgraph_to_text(subgraph, target_node_id):
    """Convert a subgraph to a natural language description for LLM consumption."""
    target = subgraph['nodes'].get(target_node_id, {})
    lines = []
    lines.append(f"=== Target Element ===")
    lines.append(f"Node ID: {target.get('id')}")
    lines.append(f"Element ID: {target.get('element_id')}")
    lines.append(f"Type: {target.get('object_tag')}")
    lines.append(f"Bounding Box Center (x, y, z): {target.get('bbox_center')}")
    lines.append(f"Bounding Box Extent (dx, dy, dz): {target.get('bbox_extent')}")
    lines.append(f"Caption: {target.get('caption')}")
    lines.append("")

    lines.append(f"=== Neighboring Elements ({len(subgraph['nodes']) - 1} neighbors) ===")
    for nid, node in subgraph['nodes'].items():
        if nid == target_node_id:
            continue
        lines.append(f"- {node.get('object_tag')} (node {nid}, element {node.get('element_id')})"
                      f" at center {node.get('bbox_center')}")
    lines.append("")

    lines.append(f"=== Relationships ({len(subgraph['edges'])} edges) ===")
    for edge in subgraph['edges']:
        relations = edge.get('relation_nl', [])
        tags = edge.get('relation_tags', [])
        for rel in relations:
            lines.append(f"- {rel}")

    return "\n".join(lines)


def sg_to_map_coords(sg_x, sg_y, offset_x, offset_y):
    """
    Convert Scene Graph world coordinates to robot map coordinates.
    map_x = sg_x - offset_x
    map_y = sg_y - offset_y
    """
    return (sg_x - offset_x, sg_y - offset_y)


def compute_approach_pose(target_center, neighbor_walls, offset_x, offset_y,
                          approach_distance=2.0):
    """
    Compute a 2D approach pose (x, y, yaw) in map coords.
    Tries to face the target from a navigable direction (away from walls).
    """
    tx, ty = sg_to_map_coords(target_center[0], target_center[1],
                               offset_x, offset_y)

    # Collect nearby wall centers to figure out which side is blocked
    wall_directions = []
    for wall in neighbor_walls:
        wc = wall.get('bbox_center', [0, 0, 0])
        wx, wy = sg_to_map_coords(wc[0], wc[1], offset_x, offset_y)
        dx = wx - tx
        dy = wy - ty
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 0.01:
            wall_directions.append((dx / dist, dy / dist))

    # Default approach: from the south (negative y direction)
    approach_dx, approach_dy = 0.0, -1.0

    if wall_directions:
        # Average wall direction and approach from the opposite side
        avg_wx = sum(d[0] for d in wall_directions) / len(wall_directions)
        avg_wy = sum(d[1] for d in wall_directions) / len(wall_directions)
        mag = math.sqrt(avg_wx * avg_wx + avg_wy * avg_wy)
        if mag > 0.01:
            # Approach from opposite side of walls
            approach_dx = -avg_wx / mag
            approach_dy = -avg_wy / mag

    goal_x = tx + approach_dx * approach_distance
    goal_y = ty + approach_dy * approach_distance
    # Yaw: face towards the target
    yaw = math.atan2(ty - goal_y, tx - goal_x)

    return (goal_x, goal_y, yaw)
