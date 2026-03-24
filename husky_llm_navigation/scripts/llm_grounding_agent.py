#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM Grounding Agent: Sends the entire Scene Graph to GPT-4o along with user
instructions, letting the LLM perform all grounding, spatial reasoning, and
target selection directly.
"""

import json
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from scene_graph_utils import extract_subgraph, subgraph_to_text


def scene_graph_to_compact_summary(scene_graph):
    """
    Convert the full scene graph into a compact text summary for LLM consumption.
    Only includes essential info (id, element_id, object_tag, bbox_center) to
    fit within context limits.
    """
    lines = []
    lines.append("=== SCENE GRAPH NODES ===")
    lines.append("Format: [node_id] element_id | object_tag | center(x, y, z) | extent(dx, dy, dz)")
    lines.append("")

    # Group by object_tag for readability
    by_tag = {}
    for node in scene_graph['nodes'].values():
        tag = node.get('object_tag', 'Unknown')
        if tag not in by_tag:
            by_tag[tag] = []
        by_tag[tag].append(node)

    for tag in sorted(by_tag.keys()):
        lines.append(f"--- {tag} ({len(by_tag[tag])} objects) ---")
        for n in by_tag[tag]:
            center = n.get('bbox_center', [0, 0, 0])
            extent = n.get('bbox_extent', [0, 0, 0])
            lines.append(
                f"  [{n['id']}] elem={n.get('element_id', '?')} | "
                f"center=({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}) | "
                f"extent=({extent[0]:.2f}, {extent[1]:.2f}, {extent[2]:.2f})"
            )
        lines.append("")

    # Add edge summaries (only relation_nl for brevity)
    lines.append("=== KEY RELATIONSHIPS ===")
    edge_count = 0
    for edge in scene_graph['edges']:
        # Only include edges involving non-Wall objects or hosted-by relations
        tags = edge.get('relation_tags', [])
        if 'hosted-by' in tags or 'fills-opening' in tags:
            src = edge['source_id']
            tgt = edge['target_id']
            for rel in edge.get('relation_nl', []):
                lines.append(f"  - {rel}")
                edge_count += 1
            if edge_count > 100:
                lines.append("  ... (truncated)")
                break

    return "\n".join(lines)


GROUNDING_SYSTEM_PROMPT = """You are a Scene Graph grounding agent for a mobile robot navigation system.

You will receive:
1. A user's natural language instruction (e.g., "Go to the nearest door", "Inspect element 387032")
2. The full Scene Graph containing all building elements (walls, doors, etc.) with their positions and relationships
3. The robot's current position in Scene Graph coordinates

Your job is to:
1. Understand the user's **intent** (navigate, inspect, check, go_to, or other)
2. **Ground the target**: Find the specific Scene Graph node that best matches the user's request by reasoning about:
   - Element IDs (if the user specifies one)
   - Object types (e.g., "door", "wall")
   - Spatial references (e.g., "nearest", "closest to me", "the door on the left")
   - Relationships (e.g., "the door connected to the hallway")
3. Extract any **task requirement** from the instruction

IMPORTANT: You must select exactly ONE target node from the Scene Graph. Use the node positions and the robot's position to resolve spatial references like "nearest" or "closest".

Respond ONLY with a valid JSON object (no markdown, no explanation):
{
  "intent": "<string: navigate|inspect|check|go_to|other>",
  "target_node_id": <integer: the node id from the Scene Graph>,
  "target_element_id": <integer: the element_id of the target>,
  "target_object_tag": "<string: the object_tag>",
  "target_bbox_center": [<x>, <y>, <z>],
  "task_requirement": "<string or null>",
  "reasoning": "<brief explanation of why this target was selected>"
}
"""


class LLMGroundingAgent:
    def __init__(self, scene_graph, model_name="gpt-4o",
                 offset_x=0.0, offset_y=0.0):
        self.scene_graph = scene_graph
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            max_tokens=2000,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        # Pre-compute compact scene graph summary
        self.sg_summary = scene_graph_to_compact_summary(scene_graph)

    def process(self, user_instruction, robot_x=0.0, robot_y=0.0):
        """
        Full pipeline: send user instruction + Scene Graph to LLM for grounding.
        Returns dict with keys: intent, target_node, subgraph_text,
                                task_requirement, reasoning, error
        """
        result = {
            'intent': None,
            'target_node': None,
            'subgraph_text': None,
            'task_requirement': None,
            'reasoning': None,
            'error': None,
        }

        # Convert robot position to Scene Graph coordinates for spatial reasoning
        robot_sg_x = robot_x + self.offset_x
        robot_sg_y = robot_y + self.offset_y

        user_msg = (
            f"## User Instruction\n"
            f"\"{user_instruction}\"\n\n"
            f"## Robot Current Position (Scene Graph coordinates)\n"
            f"x={robot_sg_x:.2f}, y={robot_sg_y:.2f}\n\n"
            f"## Scene Graph\n"
            f"{self.sg_summary}\n"
        )

        messages = [
            SystemMessage(content=GROUNDING_SYSTEM_PROMPT),
            HumanMessage(content=user_msg),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Strip markdown code fences if present
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            parsed = json.loads(content)
        except Exception as e:
            result['error'] = f"LLM grounding failed: {e}"
            return result

        # Extract results
        result['intent'] = parsed.get('intent', 'navigate')
        result['task_requirement'] = parsed.get('task_requirement')
        result['reasoning'] = parsed.get('reasoning', '')

        target_node_id = parsed.get('target_node_id')
        if target_node_id is None:
            result['error'] = "LLM did not return a target_node_id."
            return result

        # Look up the node in our scene graph
        target_node = self.scene_graph['nodes'].get(int(target_node_id))
        if target_node is None:
            # Try to find by element_id as fallback
            target_eid = parsed.get('target_element_id')
            if target_eid:
                for n in self.scene_graph['nodes'].values():
                    if n.get('element_id') == int(target_eid):
                        target_node = n
                        break

        if target_node is None:
            result['error'] = (
                f"LLM selected node {target_node_id} but it was not found "
                f"in the Scene Graph."
            )
            return result

        result['target_node'] = target_node

        # Extract subgraph around the target for VLM planner context
        subgraph = extract_subgraph(
            self.scene_graph, target_node['id'], max_depth=1
        )
        result['subgraph_text'] = subgraph_to_text(subgraph, target_node['id'])

        return result
