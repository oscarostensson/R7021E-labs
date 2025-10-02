import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
import math
import numpy as np

class Turtle_controller(Node):
    def __init__(self): 
        super().__init__('Turtle_controller')  
        self.l = 0.2
        # Subscribers
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        # Publisher
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.trajectory_pub = self.create_publisher(Marker, '/trajectory', 10)        
        self.control_timer = self.create_timer(0.1, self.control_loop)
        self.trail_pub = self.create_publisher(Marker, '/robot_trail', 10)
        self.trail_points = []  # store past positions

        r = 1
        num_points_per_circle = 100  # total 50 points
        self.x_traj = np.zeros(num_points_per_circle*2)
        self.y_traj = np.zeros(num_points_per_circle*2)

        # Top circle (center at (0, r))
        theta_top = np.linspace(-np.pi/2, 3*np.pi/2, num_points_per_circle)
        for i, t in enumerate(theta_top):
            self.x_traj[i] = r * math.cos(t)
            self.y_traj[i] = r + r * math.sin(t)

        # Bottom circle (center at (0, -r))
        theta_bottom = np.linspace(5*np.pi/2, np.pi/2, num_points_per_circle)
        for i, t in enumerate(theta_bottom):
            self.x_traj[i + num_points_per_circle] = r * math.cos(t)
            self.y_traj[i + num_points_per_circle] = -r + r * math.sin(t)

        # Shift whole trajectory so first point is at (0,0)
        x_shift = -self.x_traj[0]
        y_shift = -self.y_traj[0]
        self.x_traj += x_shift
        self.y_traj += y_shift

        self.current_index = 0
        self.target_position = (self.x_traj[self.current_index], self.y_traj[self.current_index])
        self.publish_trajectory()


    def quaternion_to_yaw(self, q):
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)
    def normalize_angle(self, angle):
        """Wrap angle to [-pi, pi]."""
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle
    def calculate_vel_cmd(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        theta = self.quaternion_to_yaw(q)
        print(theta)
        #if theta > math.pi:
        #    theta = theta  2*math.pi
        x_ref, y_ref = self.target_position
        e_x = x_ref - x
        e_y = y_ref - y
        distance = math.sqrt(e_x**2 + e_y**2)
        angle_to_goal = math.atan2(e_y, e_x)
        theta_error = angle_to_goal - theta
        theta_error = self.normalize_angle(theta_error)
        print("error: ",theta_error)
        k_v = 0.5
        k_omega = 1.0

        x_dot_ref = k_v * distance * math.cos(angle_to_goal)
        y_dot_ref = k_v * distance * math.sin(angle_to_goal)
        theta_dot_ref = k_omega * theta_error

        # original S3/S7 formulas
        s_dot_x = x_dot_ref + theta_dot_ref * (-math.sin(theta))
        s_dot_y = y_dot_ref + theta_dot_ref * ( math.cos(theta))

        v = math.cos(theta) * s_dot_x + math.sin(theta) * s_dot_y
        omega = (-math.sin(theta)/self.l) * s_dot_x + (math.cos(theta)/self.l) * s_dot_y

        # saturation
        v = max(min(v, 1.0), -1.0)
        omega = max(min(omega, 1.0), -1.0)

        return v, omega, distance

    def publish_cmd_vel(self, linear_velocity, angular_velocity):
        msg = Twist()
        msg.linear.x = linear_velocity
        msg.angular.z = angular_velocity
        self.cmd_vel_pub.publish(msg)

    def odom_callback(self, msg):
        self.current_odom = msg

    def control_loop(self):
        if hasattr(self, 'current_odom') and self.current_index < len(self.x_traj):
            v, omega, distance = self.calculate_vel_cmd(self.current_odom)
            # Store current position for trail
            x = self.current_odom.pose.pose.position.x
            y = self.current_odom.pose.pose.position.y
            self.trail_points.append((x, y))

            # Publish trail
            self.publish_trail()    
            # Move to next waypoint if close enough
            if distance < 0.25:
                if self.current_index < len(self.x_traj)-1:
                    self.target_position = (self.x_traj[self.current_index], self.y_traj[self.current_index])
                    self.current_index += 1
                elif self.current_index == len(self.x_traj) -1:
                    self.target_position = (self.x_traj[self.current_index], self.y_traj[self.current_index])
                    if distance < 0.05:
                        self.current_index += 1
                else:
                    v, omega = 0.0, 0.0  # stop at final point

            self.publish_cmd_vel(v, omega)
    def publish_trajectory(self):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 0.1  # size of each dot
        marker.scale.y = 0.1
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0 
        for x, y in zip(self.x_traj, self.y_traj):
            pt = Point()
            pt.x = x
            pt.y = y
            pt.z = 0.01
            marker.points.append(pt)

        self.trajectory_pub.publish(marker)
    def publish_trail(self):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05  # line thickness
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for (x, y) in self.trail_points:
            pt = Point()
            pt.x = x
            pt.y = y
            pt.z = 0.05
            marker.points.append(pt)

        self.trail_pub.publish(marker)

def main(args=None):
    rclpy.init(args=args)
    node = Turtle_controller()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
