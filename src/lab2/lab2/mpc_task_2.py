#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from geometry_msgs.msg import Twist

import numpy as np
import casadi as ca
import do_mpc


GOAL_X = 2
GOAL_Y = 0
GOAL_TOL = 0.05   # stop if within 2 cm


# ----------------- Define Model -----------------
def defineTBotModel():
    model_type = 'continuous'
    model = do_mpc.model.Model(model_type)

    # States
    model.set_variable(var_type='_x', var_name='x', shape=(1, 1))
    model.set_variable(var_type='_x', var_name='y', shape=(1, 1))
    th = model.set_variable(var_type='_x', var_name='th', shape=(1, 1))

    # Inputs
    vx = model.set_variable(var_type='_u', var_name='vx')
    vt = model.set_variable(var_type='_u', var_name='vt')

    # Dynamics
    model.set_rhs('x', vx * ca.cos(th))
    model.set_rhs('y', vx * ca.sin(th))
    model.set_rhs('th', vt)

    return model


def defineTBotMPC(model, ts, N):
    mpc = do_mpc.controller.MPC(model)
    setup_mpc = {
        'n_horizon': N,
        't_step': ts,
        'n_robust': 1,
        'store_full_solution': True
    }
    mpc.set_param(**setup_mpc)

    # Objective
    mterm = (model.x['x'] - GOAL_X)**2 + (model.x['y'] - GOAL_Y)**2
    lterm = (model.x['x'] - GOAL_X)**2 + (model.x['y'] - GOAL_Y)**2
    mpc.set_objective(mterm=mterm, lterm=lterm)
    mpc.set_rterm(vx=1e-2, vt=1e-2)

    # State bounds  (-1 < x,y < 1)
    mpc.bounds['lower', '_x', 'x'] = -7.0
    mpc.bounds['upper', '_x', 'x'] =  7.0
    mpc.bounds['lower', '_x', 'y'] = -7.0
    mpc.bounds['upper', '_x', 'y'] =  7.0

    # Input bounds
    mpc.bounds['lower', '_u', 'vx'] = 0.0
    mpc.bounds['upper', '_u', 'vx'] =  0.2
    mpc.bounds['lower', '_u', 'vt'] = -0.5
    mpc.bounds['upper', '_u', 'vt'] =  0.5

# Task 2 - obstacle in 1.5 - 1.5 r=0.3
# Task 3 - obstacle in 3.3 - 3.3, 2.5 - 2.5, r=0.3

    # Obstacles
    mpc.set_nl_cons(
        'obs1',
        0.55**2 - ((model.x['x'] - 0.5)**2 + (model.x['y'] - 0.5)**2),
        ub=0.0,
        soft_constraint=False
    )
    # Obstacles
    mpc.set_nl_cons(
        'obs2',
        0.55**2 - ((model.x['x'] - 1)**2 + (model.x['y'] - 1)**2),
        ub=0.0,
        soft_constraint=False
    )
 

    return mpc


class TBotMPCNode(Node):
    def __init__(self):
        super().__init__('tbot_mpc_node')

        # Parameters
        self.declare_parameter('ts', 0.1)   # MPC timestep [s]
        self.declare_parameter('N', 20)     # horizon length
        self.ts = float(self.get_parameter('ts').value)
        self.N  = int(self.get_parameter('N').value)

        # Build MPC
        self.model = defineTBotModel()
        self.model.setup()
        self.mpc = defineTBotMPC(self.model, self.ts, self.N)
        self.mpc.setup()

        # Initial guess
        self.p = np.array([0.0, 0.0, 0.0])
        self.mpc.x0 = self.p
        self.mpc.set_initial_guess()

        # ROS interfaces
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        #self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.get_logger().info(f"TBot MPC node ready (ts={self.ts}, N={self.N}).")

    # ----------------- Stop helper -----------------
    def stop_robot(self):
        """Publish a zero-velocity TwistStamped to stop the robot."""
        #cmd = TwistStamped()
        #cmd.header.stamp = self.get_clock().now().to_msg()
        # cmd.twist.linear.x = 0.0
        # cmd.twist.linear.y = 0.0
        # cmd.twist.linear.z = 0.0
        # cmd.twist.angular.x = 0.0
        # cmd.twist.angular.y = 0.0
        # cmd.twist.angular.z = 0.0

        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.linear.y = 0.0
        cmd.linear.z = 0.0
        cmd.angular.x = 0.0
        cmd.angular.y = 0.0
        cmd.angular.z = 0.0

        self.cmd_pub.publish(cmd)
        self.get_logger().info("Goal reached: robot stopped.")

    # ----------------- Odometry callback -----------
    def odom_callback(self, msg: Odometry):
        # Extract pose from odometry
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation

        # yaw from quaternion
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        th = np.arctan2(siny_cosp, cosy_cosp)

        self.p = np.array([x, y, th])

        # ---------- Goal check ----------
        if np.linalg.norm([GOAL_X - x, GOAL_Y - y]) < GOAL_TOL:
            self.stop_robot()
            return
        # ---------------------------------

        # One MPC step
        u = self.mpc.make_step(self.p)

        # Publish cmd_vel as TwistStamped
        # cmd = TwistStamped()
        # cmd.header.stamp = self.get_clock().now().to_msg()
        # cmd.twist.linear.x = float(u[0, 0])
        # cmd.twist.linear.y = 0.0
        # cmd.twist.linear.z = 0.0
        # cmd.twist.angular.x = 0.0
        # cmd.twist.angular.y = 0.0
        # cmd.twist.angular.z = float(u[1, 0])
        # self.cmd_pub.publish(cmd)

        cmd = Twist()
        cmd.linear.x = float(u[0, 0])
        cmd.linear.y = 0.0
        cmd.linear.z = 0.0
        cmd.angular.x = 0.0
        cmd.angular.y = 0.0
        cmd.angular.z = float(u[1, 0])

        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = TBotMPCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
