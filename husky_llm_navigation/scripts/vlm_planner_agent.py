#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM Planner Agent: Uses GPT-4o vision to plan navigation goals
based on Scene Graph subgraph, task requirements, and optional photo feedback.
"""

import json
import os
import base64
import math

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from scene_graph_utils import sg_to_map_coords, compute_approach_pose


PLANNER_SYSTEM_PROMPT = """You are a VLM navigation planner for a ground robot (UGV).

Given:
- A target element's subgraph (position, type, neighbors, relationships)
- The user's intent and task requirement
- The robot's current position in map coordinates
- (Optional) A photo from the robot's previous attempt and feedback

Your job is to output a 2D navigation goal (x, y, yaw_degrees) in the robot's map frame where:
- x, y: position in meters (map frame)
- yaw_degrees: heading in degrees (0 = +x axis, 90 = +y axis)

Planning guidelines:
1. For "navigate" / "go_to": Plan a position near the target, facing it.
2. For "inspect" / "check": Plan a position that gives a clear view of the target. Face the target directly. Consider which side of the target is accessible (not blocked by walls).
3. The approach_distance parameter tells you how far from the target to position. Adjust based on task needs.
4. If re-planning after a failed attempt, adjust position/angle based on the photo feedback.
5. Consider wall positions from the subgraph to avoid planning goals inside walls.
6. The robot is a ground vehicle, so only plan on the ground plane (z=0).

Respond ONLY with a valid JSON object (no markdown, no explanation):
{
  "x": <float>,
  "y": <float>,
  "yaw_degrees": <float>,
  "reasoning": "<brief explanation>"
}
"""

EVALUATOR_SYSTEM_PROMPT = """You are evaluating whether a robot has successfully completed a navigation/inspection task.

Given:
- The original task requirement
- A photo taken by the robot at its current position
- The target element description
- Previous planning context

Evaluate whether the photo satisfies the task requirement.

Respond ONLY with a valid JSON object (no markdown, no explanation):
{
  "task_complete": <true or false>,
  "feedback": "<what needs to change if not complete, or confirmation if complete>",
  "suggested_adjustment": "<if not complete: 'move_closer', 'move_left', 'move_right', 'rotate', or 'reposition'>"
}
"""


class VLMPlannerAgent:
    def __init__(self, model_name="gpt-4o", offset_x=0.0, offset_y=0.0,
                 approach_distance=2.0):
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            max_tokens=1000,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.approach_distance = approach_distance

    def _encode_image(self, image_bytes):
        """Encode image bytes to base64 for GPT-4o vision."""
        return base64.b64encode(image_bytes).decode('utf-8')

    def plan_nav_goal(self, intent, subgraph_text, task_requirement,
                      robot_x, robot_y, robot_yaw,
                      target_node, neighbor_walls=None,
                      previous_photo=None, previous_feedback=None,
                      iteration=0):
        """
        Plan a 2D nav goal using GPT-4o.

        Falls back to geometric computation if LLM fails.
        """
        # Build the user prompt
        target_center = target_node.get('bbox_center', [0, 0, 0])
        map_tx, map_ty = sg_to_map_coords(
            target_center[0], target_center[1],
            self.offset_x, self.offset_y
        )

        user_content = []
        prompt_text = (
            f"## Task\n"
            f"Intent: {intent}\n"
            f"Task requirement: {task_requirement or 'Navigate to the target and get a clear view.'}\n\n"
            f"## Coordinate System\n"
            f"All coordinates below are in the robot's MAP frame.\n"
            f"The robot started at map origin (0, 0). Scene Graph coordinates were converted using:\n"
            f"  map_x = scene_graph_x - {self.offset_x:.3f}\n"
            f"  map_y = scene_graph_y - {self.offset_y:.3f}\n\n"
            f"## Target in Map Coordinates\n"
            f"Target position (map frame): x={map_tx:.2f}, y={map_ty:.2f}\n"
            f"Target type: {target_node.get('object_tag')}\n"
            f"Target bounding box extent: {target_node.get('bbox_extent')}\n\n"
            f"## Robot State (Map Coordinates)\n"
            f"Current position: x={robot_x:.2f}, y={robot_y:.2f}, yaw={math.degrees(robot_yaw):.1f} deg\n"
            f"Approach distance: {self.approach_distance}m\n"
            f"Iteration: {iteration}\n\n"
            f"## Subgraph Context (Note: bbox_center values here are in Scene Graph coords, subtract offset to get map coords)\n"
            f"{subgraph_text}\n"
        )

        if previous_feedback:
            prompt_text += (
                f"\n## Previous Attempt Feedback\n"
                f"Feedback: {previous_feedback}\n"
                f"Please adjust the nav goal accordingly.\n"
            )

        user_content.append({"type": "text", "text": prompt_text})

        # Add previous photo if available
        if previous_photo is not None:
            b64_img = self._encode_image(previous_photo)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}
            })

        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            result = json.loads(content)
            x = float(result['x'])
            y = float(result['y'])
            yaw_deg = float(result['yaw_degrees'])
            yaw_rad = math.radians(yaw_deg)
            reasoning = result.get('reasoning', '')

            return {
                'x': x, 'y': y, 'yaw': yaw_rad,
                'reasoning': reasoning, 'source': 'vlm'
            }
        except Exception as e:
            # Fallback to geometric approach
            print(f"[VLM Planner] LLM failed ({e}), using geometric fallback.")
            walls = neighbor_walls or []
            gx, gy, gyaw = compute_approach_pose(
                target_center, walls,
                self.offset_x, self.offset_y,
                self.approach_distance
            )
            return {
                'x': gx, 'y': gy, 'yaw': gyaw,
                'reasoning': 'Geometric fallback (LLM unavailable)',
                'source': 'geometric'
            }

    def evaluate_photo(self, photo_bytes, task_requirement, target_description,
                       previous_reasoning=""):
        """
        Evaluate whether a photo satisfies the task requirement.
        Returns dict with task_complete (bool), feedback (str).
        """
        user_content = []
        prompt_text = (
            f"## Task Requirement\n{task_requirement or 'Get a clear view of the target.'}\n\n"
            f"## Target Description\n{target_description}\n\n"
            f"## Previous Planning\n{previous_reasoning}\n\n"
            f"Evaluate the following photo from the robot's camera. "
            f"Does it satisfy the task requirement?\n"
        )
        user_content.append({"type": "text", "text": prompt_text})

        b64_img = self._encode_image(photo_bytes)
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}
        })

        messages = [
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            result = json.loads(content)
            return {
                'task_complete': bool(result.get('task_complete', False)),
                'feedback': result.get('feedback', ''),
                'suggested_adjustment': result.get('suggested_adjustment', ''),
            }
        except Exception as e:
            print(f"[VLM Evaluator] Failed: {e}")
            return {
                'task_complete': False,
                'feedback': f'Evaluation failed: {e}',
                'suggested_adjustment': 'reposition',
            }
