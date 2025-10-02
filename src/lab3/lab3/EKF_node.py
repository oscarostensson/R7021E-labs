#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped

from lab3.slam_math import EKF_SLAM_Prediction, EKF_SLAM_Correction, wrap_angle
from lab3_msgs.msg import LandmarkObservation, LandmarkObservationArray
from visualization_msgs.msg import Marker, MarkerArray

class EKFSLAMNode(Node):
    def __init__(self):
        super().__init__('ekf_slam_node')

        # State init
        self.n_landmarks = 20
        self.mu = np.zeros(3 + 2 * self.n_landmarks)   # robot [x,y,theta] + landmarks
        self.Sigma = np.eye(3 + 2 * self.n_landmarks) * 1e6
        self.Sigma[:3, :3] = np.zeros((3, 3))          # robot initially known
        self.seen_mask = np.zeros(self.n_landmarks, dtype=bool)

        # Noise matrices
        self.Rx = np.diag([0.01, 0.01, 0.01])        # motion noise
        self.Q = np.diag([0.1, np.deg2rad(5)])       # observation noise

        self.last_time = self.get_clock().now()

        # ROS subs/pubs
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(LandmarkObservationArray, '/landmarks', self.landmark_callback, 10)

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/slam_pose', 10)
        self.landmark_pub = self.create_publisher(MarkerArray, '/slam_landmarks', 10)
        # Logging
        self.get_logger().info("EKF SLAM node started ✅")
        self.get_logger().info("Subscribed to topics: /odom, /landmarks")
        self.get_logger().info("Publishing pose on topic: /slam_pose, /slam_landmarks")

    def odom_callback(self, msg: Odometry):
        # Extract linear and angular velocity
        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z

        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now

        self.mu, self.Sigma = EKF_SLAM_Prediction(
            self.mu, self.Sigma, np.array([v, w]), self.Rx, dt
        )
        self.publish_landmarks()
        self.publish_pose()

    def landmark_callback(self, msg: LandmarkObservationArray):
        z_list, c_list = [], []
        for idx, obs in enumerate(msg.observations):
            z = np.array([obs.range, obs.bearing])
            # Prefer the ID if available, else fallback to array index
            j = obs.id if obs.id >= 0 else idx
            z_list.append(z)
            c_list.append(j)

        self.mu, self.Sigma, self.seen_mask = EKF_SLAM_Correction(
            self.mu, self.Sigma, z_list, c_list, self.Q, self.seen_mask
        )
        self.publish_landmarks()
        self.publish_pose()

    def publish_pose(self):
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "map"

        pose_msg.pose.pose.position.x = float(self.mu[0])
        pose_msg.pose.pose.position.y = float(self.mu[1])
        # Orientation: yaw only → convert to quaternion
        th = float(self.mu[2])
        pose_msg.pose.pose.orientation.z = np.sin(th / 2.0)
        pose_msg.pose.pose.orientation.w = np.cos(th / 2.0)

        pose_msg.pose.covariance[0] = self.Sigma[0, 0]
        pose_msg.pose.covariance[7] = self.Sigma[1, 1]
        pose_msg.pose.covariance[35] = self.Sigma[2, 2]

        self.pose_pub.publish(pose_msg)
    def publish_landmarks(self):
        markers = MarkerArray()
        for j in range(self.n_landmarks):
            if self.seen_mask[j]:  # only show initialized landmarks
                m = Marker()
                m.header.stamp = self.get_clock().now().to_msg()
                m.header.frame_id = "map"
                m.id = j
                m.type = Marker.SPHERE
                m.action = Marker.ADD
                m.scale.x = 0.1
                m.scale.y = 0.1
                m.scale.z = 0.1
                m.color.r = 0.0
                m.color.g = 1.0
                m.color.b = 0.0
                m.color.a = 1.0
                m.pose.position.x = float(self.mu[3 + 2*j])
                m.pose.position.y = float(self.mu[3 + 2*j + 1])
                m.pose.position.z = 0.0
                markers.markers.append(m)

        self.landmark_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = EKFSLAMNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
