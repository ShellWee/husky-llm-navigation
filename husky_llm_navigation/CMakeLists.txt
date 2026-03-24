cmake_minimum_required(VERSION 3.0.2)
project(husky_llm_navigation)

find_package(catkin REQUIRED)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/llm_navigation_node.py
  scripts/scene_graph_utils.py
  scripts/llm_grounding_agent.py
  scripts/vlm_planner_agent.py
  scripts/navigation_executor.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(
  DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
