#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist  # if your base wants Twist, see note at bottom

import numpy as np
import casadi as ca
import do_mpc

# =======================
# Circle parameters (set here)
# =======================
CIRC_CENTER_X = 0.5  # circle center x
CIRC_CENTER_Y = 0.5   # circle center y
CIRC_RADIUS   = 0.5   # circle radius (meters)
CIRC_PERIOD   = 30.0  # seconds per revolution
PHI_LEAD_DEG  = 15.0  # look-ahead along the circle (try 15–45°)

# =======================
# Model
# =======================
def define_tbot_model():
    model = do_mpc.model.Model('continuous')

    # States
    x  = model.set_variable(var_type='_x',   var_name='x',  shape=(1, 1))
    y  = model.set_variable(var_type='_x',   var_name='y',  shape=(1, 1))
    th = model.set_variable(var_type='_x',   var_name='th', shape=(1, 1))

    # Inputs
    vx = model.set_variable(var_type='_u',   var_name='vx')
    vt = model.set_variable(var_type='_u',   var_name='vt')

    # Time-varying reference (filled each step)
    xr = model.set_variable(var_type='_tvp', var_name='xr')
    yr = model.set_variable(var_type='_tvp', var_name='yr')

    # Unicycle dynamics
    model.set_rhs('x',  vx * ca.cos(th))
    model.set_rhs('y',  vx * ca.sin(th))
    model.set_rhs('th', vt)

    return model

def define_tbot_mpc(model, ts, N):
    mpc = do_mpc.controller.MPC(model)
    mpc.set_param(
        n_horizon=N,
        t_step=ts,
        n_robust=0,
        store_full_solution=False,
        nlpsol_opts={
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.sb': 'yes',
            'ipopt.max_iter': 50,
            'ipopt.tol': 1e-2
        }
    )

    x, y, th = model.x['x'], model.x['y'], model.x['th']
    xr, yr   = model.tvp['xr'], model.tvp['yr']

    # --- Costs ---
    # Track the carrot point (xr,yr)
    pos_err = (x - xr)**2 + (y - yr)**2
    th_ref  = ca.atan2(yr - y, xr - x)
    e_th    = th - th_ref
    e_th_wrapped = ca.atan2(ca.sin(e_th), ca.cos(e_th))

    # Stay on the ring (radius error)
    radial_err = ((x - CIRC_CENTER_X)**2 + (y - CIRC_CENTER_Y)**2) - (CIRC_RADIUS**2)

    mpc.set_objective(
        mterm = 3.0 * pos_err + 2.0 * radial_err**2,
        lterm = 1.0 * pos_err + 1.0 * radial_err**2 + 0.01 * e_th_wrapped**2
    )

    # Make spinning more expensive than translating
    mpc.set_rterm(vx=5e-3, vt=2e-1)

    # Bounds
    mpc.bounds['lower', '_x', 'x'] = -10.0
    mpc.bounds['upper', '_x', 'x'] =  10.0
    mpc.bounds['lower', '_x', 'y'] = -10.0
    mpc.bounds['upper', '_x', 'y'] =  10.0

    # Encourage forward motion (avoid stop–turn–go)
    mpc.bounds['lower', '_u', 'vx'] = 0.0   # was 0.0; set to -0.05 if slight reverse is ok
    mpc.bounds['upper', '_u', 'vx'] = 0.2
    mpc.bounds['lower', '_u', 'vt'] = -0.5
    mpc.bounds['upper', '_u', 'vt'] =  0.5

    # Obstacles
    mpc.set_nl_cons(
        'obs1',
        0.4**2 - ((model.x['x'] - 0)**2 + (model.x['y'] - 1.15)**2),
        ub=0.0,
        soft_constraint=False
    )


    # NOTE: tvp_fun is set in the Node so it can use the current state self.p.
    return mpc

# =======================
# ROS2 Node
# =======================
class TBotMPCNode(Node):
    def __init__(self):
        super().__init__('tbot_mpc_circle_node')

        # Timing as ROS params (keep configurable)
        self.declare_parameter('ts', 0.1)
        self.declare_parameter('N',  20)
        self.ts = float(self.get_parameter('ts').value)
        self.N  = int(self.get_parameter('N').value)

        # Build model/MPC
        self.model = define_tbot_model()
        self.model.setup()
        self.mpc = define_tbot_mpc(self.model, self.ts, self.N)

        # Initial state guess (also used by tvp_fun)
        self.p = np.array([0.0, 0.0, 0.0])
        self.mpc.x0 = self.p.reshape(-1, 1)

        # ---- TVP: carrot-chase relative to current state ----
        tvp_template = self.mpc.get_tvp_template()
        omega = (2.0 * np.pi) / float(CIRC_PERIOD)
        phi_lead = np.deg2rad(PHI_LEAD_DEG)

        def tvp_fun(t_now):
            # Angle of the robot around the circle center
            px, py, _ = self.p
            dx = px - CIRC_CENTER_X
            dy = py - CIRC_CENTER_Y
            # Fallback if at the center (undefined angle)
            if dx*dx + dy*dy < 1e-6:
                base_angle = 0.0
            else:
                base_angle = np.arctan2(dy, dx)

            # Fill the horizon with points ahead along the circle
            for k in range(len(tvp_template['_tvp'])):
                angle = base_angle + phi_lead + omega * (k + 1) * self.ts
                tvp_template['_tvp', k, 'xr'] = CIRC_CENTER_X + CIRC_RADIUS * np.cos(angle)
                tvp_template['_tvp', k, 'yr'] = CIRC_CENTER_Y + CIRC_RADIUS * np.sin(angle)
            return tvp_template

        self.mpc.set_tvp_fun(tvp_fun)
        # -----------------------------------------------------

        self.mpc.setup()
        self.mpc.set_initial_guess()

        # ROS I/O
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.get_logger().info(
            f"Circle tracking MPC ready: center=({CIRC_CENTER_X:.2f},{CIRC_CENTER_Y:.2f}), "
            f"r={CIRC_RADIUS:.2f}, period={CIRC_PERIOD:.2f}s, lead={PHI_LEAD_DEG:.1f}°, "
            f"ts={self.ts}, N={self.N}."
        )

    def odom_callback(self, msg: Odometry):
        # Pose from odom
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation

        # Quaternion -> yaw
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        th = np.arctan2(siny_cosp, cosy_cosp)

        self.p = np.array([x, y, th])

        # Solve one MPC step and publish
        try:
            u = self.mpc.make_step(self.p)
        except Exception as e:
            self.get_logger().warn(f"MPC solve failed: {e}. Sending zero cmd.")
            self.publish_zero()
            return

        cmd = Twist()
        #cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.linear.x  = float(u[0, 0])
        cmd.angular.z = float(u[1, 0])
        self.cmd_pub.publish(cmd)

    def publish_zero(self):
        cmd = Twist()
        #cmd.header.stamp = self.get_clock().now().to_msg()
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