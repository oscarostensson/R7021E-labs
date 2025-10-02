#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PointStamped
import numpy as np

from lab3_msgs.msg import LandmarkObservation, LandmarkObservationArray
from visualization_msgs.msg import Marker, MarkerArray

class FeatureExtractionNode(Node):
    def __init__(self):
        super().__init__("feature_extraction_node")
        self.subscription = self.create_subscription(
            LaserScan, "/scan", self.lidar_callback, 10)
        self.publisher = self.create_publisher(
            LandmarkObservationArray, "/landmarks", 10)
                # Logging

        self.get_logger().info("Feature extraction node started ✅")
        self.get_logger().info("Subscribed to topics: /scan")
        self.get_logger().info("Publishing pose on topic: /landmarks")


    def lidar_callback(self, msg: LaserScan):
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment

        # Replace inf/nan with np.nan and mask them out
        ranges = np.where(np.isinf(ranges), np.nan, ranges)
        valid = ~np.isnan(ranges)

        ranges = ranges[valid]
        angles = angles[valid]

        # Convert to Cartesian
        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)
        points = np.vstack((xs, ys)).T

        if len(points) == 0:
            return  # nothing detected

        # === Simple clustering ===
        clusters = []
        current_cluster = [points[0]]
        for i in range(1, len(points)):
            if np.linalg.norm(points[i] - points[i-1]) < 0.2:  # 20 cm threshold
                current_cluster.append(points[i])
            else:
                clusters.append(np.array(current_cluster))
                current_cluster = [points[i]]
        if len(current_cluster) > 0:
            clusters.append(np.array(current_cluster))

        # === Landmark extraction: cluster centroid ===
        obs_array = LandmarkObservationArray()
        for idx, cluster in enumerate(clusters):
            if len(cluster) < 3:
                continue
            cx, cy = np.mean(cluster, axis=0)
            r = np.sqrt(cx**2 + cy**2)
            bearing = np.arctan2(cy, cx)

            obs = LandmarkObservation()
            obs.id = idx
            obs.range = float(r)
            obs.bearing = float(bearing)
            obs_array.observations.append(obs)

        self.publisher.publish(obs_array)

    
def main(args=None):
    rclpy.init(args=args)
    node = FeatureExtractionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
