#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Navigation Executor: ROS interface for sending move_base goals,
capturing camera images, and reading robot pose from TF.
"""

import rospy
import math
import cv2
import numpy as np
from cv_bridge import CvBridge
import actionlib
import tf

from geometry_msgs.msg import PoseStamped, Quaternion
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from sensor_msgs.msg import Image
from tf.transformations import quaternion_from_euler, euler_from_quaternion


class NavigationExecutor:
    def __init__(self, camera_topic="/realsense/color/image_raw"):
        self.bridge = CvBridge()
        self.camera_topic = camera_topic
        self.tf_listener = tf.TransformListener()

        # Connect to move_base action server
        rospy.loginfo("[NavExecutor] Connecting to move_base action server...")
        self.move_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        self.move_client.wait_for_server(timeout=rospy.Duration(30.0))
        rospy.loginfo("[NavExecutor] Connected to move_base.")

    def send_nav_goal(self, x, y, yaw, frame="map", timeout=120.0):
        """
        Send a 2D navigation goal to move_base and wait for result.
        Returns (success: bool, message: str).
        """
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = frame
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        goal.target_pose.pose.position.z = 0.0

        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)
        goal.target_pose.pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)

        rospy.loginfo(
            f"[NavExecutor] Sending goal: x={x:.2f}, y={y:.2f}, "
            f"yaw={math.degrees(yaw):.1f} deg"
        )

        self.move_client.send_goal(goal)
        finished = self.move_client.wait_for_result(
            timeout=rospy.Duration(timeout)
        )

        if finished:
            state = self.move_client.get_state()
            if state == actionlib.GoalStatus.SUCCEEDED:
                return True, "Goal reached successfully."
            else:
                return False, f"Navigation failed with state: {state}"
        else:
            self.move_client.cancel_goal()
            return False, "Navigation timed out."

    def capture_image(self, timeout=5.0):
        """
        Capture a single image from the camera topic.
        Returns JPEG-encoded bytes, or None on failure.
        """
        try:
            rospy.loginfo(f"[NavExecutor] Capturing image from {self.camera_topic}...")
            msg = rospy.wait_for_message(
                self.camera_topic, Image, timeout=timeout
            )
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            # Encode as JPEG
            success, buffer = cv2.imencode('.jpg', cv_image,
                                           [cv2.IMWRITE_JPEG_QUALITY, 85])
            if success:
                rospy.loginfo("[NavExecutor] Image captured successfully.")
                return buffer.tobytes()
            else:
                rospy.logwarn("[NavExecutor] Failed to encode image.")
                return None
        except rospy.ROSException as e:
            rospy.logwarn(f"[NavExecutor] Image capture timeout: {e}")
            return None
        except Exception as e:
            rospy.logwarn(f"[NavExecutor] Image capture error: {e}")
            return None

    def get_robot_pose(self, target_frame="map", source_frame="base_link"):
        """
        Get current robot pose from TF.
        Returns (x, y, yaw) or None on failure.
        """
        try:
            self.tf_listener.waitForTransform(
                target_frame, source_frame,
                rospy.Time(0), rospy.Duration(2.0)
            )
            (trans, rot) = self.tf_listener.lookupTransform(
                target_frame, source_frame, rospy.Time(0)
            )
            x, y = trans[0], trans[1]
            _, _, yaw = euler_from_quaternion(rot)
            return (x, y, yaw)
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException) as e:
            rospy.logwarn(f"[NavExecutor] TF lookup failed: {e}")
            return None
