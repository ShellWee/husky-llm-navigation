#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import rospy
from geometry_msgs.msg import PoseStamped, Quaternion
from std_msgs.msg import Header
from tf.transformations import quaternion_from_euler
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal

def quat_from_yaw(yaw_rad):
    qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw_rad)
    return Quaternion(x=qx, y=qy, z=qz, w=qw)

def make_pose_stamped(frame, x, y, z, qx, qy, qz, qw):
    ps = PoseStamped()
    ps.header = Header(stamp=rospy.Time.now(), frame_id=frame)
    ps.pose.position.x = float(x)
    ps.pose.position.y = float(y)
    ps.pose.position.z = float(z)
    ps.pose.orientation.x = float(qx)
    ps.pose.orientation.y = float(qy)
    ps.pose.orientation.z = float(qz)
    ps.pose.orientation.w = float(qw)
    return ps

def send_goal_topic(topic, pose_stamped):
    pub = rospy.Publisher(topic, PoseStamped, queue_size=1, latch=True)
    # wait for at least one connection to avoid dropping the latched message
    for _ in range(50):
        if pub.get_num_connections() > 0:
            break
        rospy.sleep(0.02)
    pub.publish(pose_stamped)
    rospy.loginfo("Published goal to %s: (%.3f, %.3f), q=(%.6f,%.6f,%.6f,%.6f)",
                  topic,
                  pose_stamped.pose.position.x, pose_stamped.pose.position.y,
                  pose_stamped.pose.orientation.x, pose_stamped.pose.orientation.y,
                  pose_stamped.pose.orientation.z, pose_stamped.pose.orientation.w)

def send_goal_action(frame, x, y, z, qx, qy, qz, qw, server='move_base'):
    client = actionlib.SimpleActionClient(server, MoveBaseAction)
    rospy.loginfo("Waiting for action server '%s'...", server)
    client.wait_for_server()
    goal = MoveBaseGoal()
    goal.target_pose = make_pose_stamped(frame, x, y, z, qx, qy, qz, qw)
    rospy.loginfo("Sending goal to action server: (%.3f, %.3f)", float(x), float(y))
    client.sendGoal(goal)
    finished = client.wait_for_result()
    state = client.get_state()
    rospy.loginfo("Action finished: %s (state=%d)", str(finished), state)

def parse_args():
    p = argparse.ArgumentParser(description="Send 2D navigation goals to move_base")
    p.add_argument("--frame", default="map", help="Frame id for the goal (e.g., map or odom)")
    p.add_argument("--topic", default="/move_base_simple/goal",
                   help="Topic to publish PoseStamped to (ignored when --use-action)")
    p.add_argument("--x", type=float, help="Goal x (meters)")
    p.add_argument("--y", type=float, help="Goal y (meters)")
    p.add_argument("--z", type=float, default=0.0, help="Goal z (usually 0.0 for ground robots)")
    p.add_argument("--yaw", type=float, help="Yaw in radians")
    p.add_argument("--yaw-deg", type=float, help="Yaw in degrees")
    p.add_argument("--qx", type=float, help="Quaternion x")
    p.add_argument("--qy", type=float, help="Quaternion y")
    p.add_argument("--qz", type=float, help="Quaternion z")
    p.add_argument("--qw", type=float, help="Quaternion w")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="Interactive mode: enter goals line-by-line in the terminal")
    p.add_argument("--use-action", action="store_true",
                   help="Use actionlib (move_base) and wait for result")
    return p.parse_args()

def have_quat(a):
    return all(v is not None for v in (a.qx, a.qy, a.qz, a.qw))

def have_xy(a):
    return (a.x is not None) and (a.y is not None)

def args_to_pose(args):
    if not have_xy(args):
        raise ValueError("x and y are required")
    if have_quat(args):
        q = Quaternion(x=args.qx, y=args.qy, z=args.qz, w=args.qw)
    else:
        if args.yaw is None and args.yaw_deg is None:
            raise ValueError("Provide either --yaw (rad), --yaw-deg, or a quaternion (--qx --qy --qz --qw)")
        yaw_rad = args.yaw if args.yaw is not None else (args.yaw_deg * 3.141592653589793 / 180.0)
        q = quat_from_yaw(yaw_rad)
    return make_pose_stamped(args.frame, args.x, args.y, args.z, q.x, q.y, q.z, q.w)

def interactive_loop(args):
    rospy.loginfo("Interactive mode. Enter either:")
    rospy.loginfo("  x y yaw_deg")
    rospy.loginfo("  x y qx qy qz qw")
    rospy.loginfo("Type 'q' or Ctrl+C to quit.")
    while not rospy.is_shutdown():
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            break
        parts = line.replace(",", " ").split()
        try:
            if len(parts) == 3:
                x, y, yaw_deg = map(float, parts)
                q = quat_from_yaw(yaw_deg * 3.141592653589793 / 180.0)
                ps = make_pose_stamped(args.frame, x, y, 0.0, q.x, q.y, q.z, q.w)
            elif len(parts) == 6:
                x, y, qx, qy, qz, qw = map(float, parts)
                ps = make_pose_stamped(args.frame, x, y, 0.0, qx, qy, qz, qw)
            else:
                rospy.logwarn("Unrecognized format. Use: 'x y yaw_deg' or 'x y qx qy qz qw'")
                continue
            if args.use_action:
                send_goal_action(args.frame, ps.pose.position.x, ps.pose.position.y, ps.pose.position.z,
                                 ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w)
            else:
                send_goal_topic(args.topic, ps)
        except Exception as e:
            rospy.logerr("Failed to parse/send goal: %s", e)

def main():
    args = parse_args()
    rospy.init_node("send_goal_cli", anonymous=True)
    args.frame = "odom"
    if args.interactive:
        interactive_loop(args)
        return

    if not have_xy(args):
        rospy.logerr("x and y are required (or use -i for interactive mode).")
        sys.exit(2)

    ps = args_to_pose(args)

    if args.use_action:
        send_goal_action(args.frame, ps.pose.position.x, ps.pose.position.y, ps.pose.position.z,
                         ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w)
    else:
        send_goal_topic(args.topic, ps)

if __name__ == "__main__":
    main()