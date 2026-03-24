#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM Navigation Node: Main orchestrator for the LLM Agent + VLM navigation system.

Provides an interactive text interface where users can issue natural language
navigation/inspection commands. The system:
1. Grounds the target in the Scene Graph (LLM Agent)
2. Plans a 2D nav goal (VLM Planner)
3. Navigates the robot (move_base / DWA)
4. Captures a photo and evaluates task completion (VLM Evaluator)
5. Iterates until task is complete or max iterations reached
"""

import sys
import os
import math
import rospy
import rospkg

# Add scripts directory to Python path for local imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from scene_graph_utils import load_scene_graph, sg_to_map_coords
from llm_grounding_agent import LLMGroundingAgent
from vlm_planner_agent import VLMPlannerAgent
from navigation_executor import NavigationExecutor


class LLMNavigationNode:
    def __init__(self):
        rospy.init_node('llm_navigation_node', anonymous=False)

        # Load parameters
        self.scene_graph_path = rospy.get_param(
            '~scene_graph_path', ''
        )
        self.offset_x = rospy.get_param('~origin_offset_x', 35.335)
        self.offset_y = rospy.get_param('~origin_offset_y', 33.19)
        self.model_name = rospy.get_param('~openai_model', 'gpt-4o')
        self.max_iterations = rospy.get_param('~max_iterations', 5)
        self.approach_distance = rospy.get_param('~approach_distance', 2.0)
        self.camera_topic = rospy.get_param(
            '~camera_topic', '/realsense/color/image_raw'
        )

        # Resolve scene graph path
        if '$(find' in self.scene_graph_path:
            # Manual resolve for roslaunch substitution
            pkg_name = self.scene_graph_path.split('$(find ')[1].split(')')[0]
            rest = self.scene_graph_path.split(')')[1]
            rospack = rospkg.RosPack()
            pkg_path = rospack.get_path(pkg_name)
            self.scene_graph_path = pkg_path + rest

        # If path still not valid, try default
        if not os.path.isfile(self.scene_graph_path):
            rospack = rospkg.RosPack()
            try:
                default_path = os.path.join(
                    rospack.get_path('husky_gazebo'),
                    'scene_graph_test_door.json'
                )
                if os.path.isfile(default_path):
                    self.scene_graph_path = default_path
            except Exception:
                pass

        rospy.loginfo(f"[LLMNav] Scene graph: {self.scene_graph_path}")
        rospy.loginfo(f"[LLMNav] Offset: ({self.offset_x}, {self.offset_y})")
        rospy.loginfo(f"[LLMNav] Model: {self.model_name}")
        rospy.loginfo(f"[LLMNav] Max iterations: {self.max_iterations}")

        # Load scene graph
        rospy.loginfo("[LLMNav] Loading scene graph...")
        self.scene_graph = load_scene_graph(self.scene_graph_path)
        num_nodes = len(self.scene_graph['nodes'])
        num_edges = len(self.scene_graph['edges'])
        rospy.loginfo(
            f"[LLMNav] Scene graph loaded: {num_nodes} nodes, {num_edges} edges"
        )

        # Initialize agents
        rospy.loginfo("[LLMNav] Initializing LLM Grounding Agent...")
        self.grounding_agent = LLMGroundingAgent(
            self.scene_graph, model_name=self.model_name,
            offset_x=self.offset_x, offset_y=self.offset_y,
        )

        rospy.loginfo("[LLMNav] Initializing VLM Planner Agent...")
        self.vlm_planner = VLMPlannerAgent(
            model_name=self.model_name,
            offset_x=self.offset_x,
            offset_y=self.offset_y,
            approach_distance=self.approach_distance,
        )

        rospy.loginfo("[LLMNav] Initializing Navigation Executor...")
        self.nav_executor = NavigationExecutor(
            camera_topic=self.camera_topic
        )

        rospy.loginfo("[LLMNav] System ready!")

    def execute_task(self, user_instruction):
        """Execute a full navigation task from a user instruction."""
        print(f"\n{'='*60}")
        print(f"  TASK: {user_instruction}")
        print(f"{'='*60}")

        # Step 1: Ground target in Scene Graph
        print("\n[Step 1] Grounding target in Scene Graph (LLM)...")
        # Get robot pose for spatial reasoning (e.g., 'nearest door')
        robot_pose = self.nav_executor.get_robot_pose()
        robot_x_init = robot_pose[0] if robot_pose else 0.0
        robot_y_init = robot_pose[1] if robot_pose else 0.0
        grounding_result = self.grounding_agent.process(
            user_instruction,
            robot_x=robot_x_init,
            robot_y=robot_y_init,
        )

        if grounding_result['error']:
            print(f"  ERROR: {grounding_result['error']}")
            return False

        intent = grounding_result['intent']
        target_node = grounding_result['target_node']
        subgraph_text = grounding_result['subgraph_text']
        task_requirement = grounding_result['task_requirement']

        target_center = target_node.get('bbox_center', [0, 0, 0])
        map_tx, map_ty = sg_to_map_coords(
            target_center[0], target_center[1],
            self.offset_x, self.offset_y
        )

        reasoning = grounding_result.get('reasoning', '')

        print(f"  Intent: {intent}")
        print(f"  Target: {target_node.get('object_tag')} "
              f"(element {target_node.get('element_id')})")
        print(f"  Scene Graph pos: ({target_center[0]:.2f}, {target_center[1]:.2f})")
        print(f"  Map position: ({map_tx:.2f}, {map_ty:.2f})")
        print(f"  Task requirement: {task_requirement}")
        print(f"  Grounding reasoning: {reasoning}")

        # Get neighbor walls for geometric fallback
        from scene_graph_utils import extract_subgraph
        subgraph = extract_subgraph(self.scene_graph, target_node['id'])
        neighbor_walls = [
            n for n in subgraph['nodes'].values()
            if n.get('object_tag', '').lower() == 'wall'
            and n['id'] != target_node['id']
        ]

        # Iterative planning loop
        previous_photo = None
        previous_feedback = None
        previous_reasoning = ""

        for iteration in range(self.max_iterations):
            print(f"\n{'─'*40}")
            print(f"  Iteration {iteration + 1}/{self.max_iterations}")
            print(f"{'─'*40}")

            # Get current robot pose
            robot_pose = self.nav_executor.get_robot_pose()
            if robot_pose is None:
                print("  WARNING: Could not get robot pose, using (0, 0, 0)")
                robot_pose = (0.0, 0.0, 0.0)
            robot_x, robot_y, robot_yaw = robot_pose
            print(f"  Robot at: ({robot_x:.2f}, {robot_y:.2f}), "
                  f"yaw={math.degrees(robot_yaw):.1f} deg")

            # Step 2: Plan nav goal
            print("\n[Step 2] Planning navigation goal (VLM)...")
            plan = self.vlm_planner.plan_nav_goal(
                intent=intent,
                subgraph_text=subgraph_text,
                task_requirement=task_requirement,
                robot_x=robot_x,
                robot_y=robot_y,
                robot_yaw=robot_yaw,
                target_node=target_node,
                neighbor_walls=neighbor_walls,
                previous_photo=previous_photo,
                previous_feedback=previous_feedback,
                iteration=iteration,
            )

            goal_x = plan['x']
            goal_y = plan['y']
            goal_yaw = plan['yaw']
            reasoning = plan.get('reasoning', '')
            source = plan.get('source', 'vlm')

            print(f"  Nav goal: ({goal_x:.2f}, {goal_y:.2f}), "
                  f"yaw={math.degrees(goal_yaw):.1f} deg")
            print(f"  Source: {source}")
            print(f"  Reasoning: {reasoning}")
            previous_reasoning = reasoning

            # Step 3: Navigate
            print("\n[Step 3] Navigating to goal...")
            nav_success, nav_msg = self.nav_executor.send_nav_goal(
                goal_x, goal_y, goal_yaw
            )
            print(f"  Result: {nav_msg}")

            if not nav_success:
                print("  Navigation failed, will try re-planning...")
                previous_feedback = f"Navigation failed: {nav_msg}. Try a different position."
                continue

            # Step 4: Capture photo
            print("\n[Step 4] Capturing photo...")
            rospy.sleep(1.0)  # Brief pause to stabilize
            photo = self.nav_executor.capture_image()

            if photo is None:
                print("  WARNING: Failed to capture photo.")
                previous_feedback = "Could not capture photo. Try moving to a better position."
                continue

            previous_photo = photo
            print(f"  Photo captured ({len(photo)} bytes)")

            # Step 5: Evaluate task completion
            print("\n[Step 5] Evaluating task completion (VLM)...")
            target_desc = (
                f"{target_node.get('object_tag')} "
                f"(element {target_node.get('element_id')})"
            )
            evaluation = self.vlm_planner.evaluate_photo(
                photo_bytes=photo,
                task_requirement=task_requirement or "Get a clear view of the target.",
                target_description=target_desc,
                previous_reasoning=previous_reasoning,
            )

            task_complete = evaluation.get('task_complete', False)
            feedback = evaluation.get('feedback', '')
            adjustment = evaluation.get('suggested_adjustment', '')

            print(f"  Task complete: {task_complete}")
            print(f"  Feedback: {feedback}")

            if task_complete:
                print(f"\n{'='*60}")
                print(f"  TASK COMPLETED SUCCESSFULLY!")
                print(f"{'='*60}")
                return True

            # Prepare for next iteration
            previous_feedback = (
                f"Previous attempt feedback: {feedback}. "
                f"Suggested adjustment: {adjustment}."
            )
            print(f"  Re-planning with adjustment: {adjustment}")

        # Max iterations reached
        print(f"\n{'='*60}")
        print(f"  MAX ITERATIONS REACHED ({self.max_iterations})")
        print(f"  Task may not be fully complete.")
        print(f"{'='*60}")
        return False

    def run(self):
        """Interactive input loop."""
        print("\n" + "=" * 60)
        print("  LLM Agent Navigation System for Husky")
        print("  Type your command, or 'quit' to exit.")
        print("=" * 60)
        print("\nExamples:")
        print("  Navigate to element 387032")
        print("  Inspect element 388611, check if the door is open")
        print("  Go to the nearest door")
        print()

        while not rospy.is_shutdown():
            try:
                user_input = input("Enter command> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                break

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'q'):
                print("Exiting...")
                break

            try:
                self.execute_task(user_input)
            except Exception as e:
                print(f"\nERROR during task execution: {e}")
                import traceback
                traceback.print_exc()

            print()  # Blank line before next prompt


def main():
    try:
        node = LLMNavigationNode()
        node.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
