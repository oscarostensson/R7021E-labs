import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import time
import math


class Turtle_controller(Node):
    def __init__(self): 
        super().__init__('Turtle_controller')  
        self.l = 0.2
        # Subscribers
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        # Publisher
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.control_timer = self.create_timer(0.1, self.control_loop)

    def quaternion_to_yaw(self, q):
        """Convert quaternion to yaw (theta) in radians."""
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def calculate_vel_cmd(self, msg: Odometry):
        q = msg.pose.pose.orientation
        theta = self.quaternion_to_yaw(q)

        x_dot = msg.twist.twist.linear.x
        y_dot = msg.twist.twist.linear.y
        theta_dot = msg.twist.twist.angular.z
        s_dot_x = x_dot + theta_dot * (-math.sin(theta))
        s_dot_y = y_dot + theta_dot * ( math.cos(theta))

        v = math.cos(theta) * s_dot_x + math.sin(theta) * s_dot_y
        omega = (-math.sin(theta) / self.l) * s_dot_x + (math.cos(theta) / self.l) * s_dot_y
        print(x_dot,y_dot,theta_dot,s_dot_x,s_dot_y,v,omega)

        return v, omega

    def publish_cmd_vel(self, linear_velocity, angular_velocity):
        msg = Twist()
        msg.linear.x = linear_velocity
        msg.angular.z = angular_velocity
        self.cmd_vel_pub.publish(msg)

    def odom_callback(self, msg):
        self.current_odom = msg

    def control_loop(self):
        if hasattr(self, 'current_odom'):
            v, omega = self.calculate_vel_cmd(self.current_odom)
            #print(f"v={v:.3f}, omega={omega:.3f}")
            self.publish_cmd_vel(v, omega)




def main(args=None):
    rclpy.init(args=args)
    node = Turtle_controller()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.device.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
