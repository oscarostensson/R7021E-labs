import numpy as np
import matplotlib.pyplot as plt

# --- Auxiliary matrix ---
def Fx_embed(n:int) -> np.ndarray:
    """
    Create the auxiliary matrix Fx to embed 3x3 matrices into 
    the top-left corner of nxn matrices.
    Args:
    - n (int): size of the full state (robot + landmarks)
    Returns:
    - Fx (np.ndarray): 3x3 identity matrix embedded in the top-left corner of a 3xn matrix
    """
    Fx = np.zeros((3, n))
    Fx[:3,:3] = np.eye(3)
    return Fx

# --- Incremental motion model ---
def motion_increment(theta:float, u:np.ndarray, dt:float) -> np.ndarray:
    """
    Compute the incremental motion given the current state, control input, and time step.
    Args:
    - theta (float): current orientation of the robot
    - u (np.ndarray): control input (v, w) where v is linear velocity and w is angular velocity
    - dt (float): time step 
    Returns:
    - inc (np.ndarray): incremental motion as a numpy array [dx, dy, dtheta]
    """
    v, w = u
    # Handle straight line case
    if abs(w) < 1e-9:
        inc = np.array([
            v * dt * np.cos(theta),
            v * dt * np.sin(theta),
            0.0
        ])
        return inc
    # General case
    th2 = theta + w*dt
    inc = np.array([
        -(v/w)*np.sin(theta) + (v/w)*np.sin(th2),
        (v/w)*np.cos(theta) - (v/w)*np.cos(th2),
        w*dt
    ])
    return inc

# --- Inner Jacobian of motion model ---
def G_inner(theta:float, u:np.ndarray, dt:float) -> np.ndarray:
    """
    Compute the inner Jacobian of the motion model with respect to the state.
    Args:
    - theta (float): current orientation of the robot
    - u (np.ndarray): control input (v, w) where v is linear velocity and w is angular velocity
    - dt (float): time step
    Returns:
    - J (np.ndarray): 3x3 Jacobian matrix
    """
    v, w = u
    J = np.zeros((3,3))
    # Handle straight line case
    if abs(w) < 1e-9:
        J[0,2] = -v*np.sin(theta)*dt
        J[1,2] =  v*np.cos(theta)*dt
        return J
    # General case
    th2 = theta + w*dt
    J[0,2] = -(v/w)*np.cos(theta) + (v/w)*np.cos(th2)
    J[1,2] = -(v/w)*np.sin(theta) + (v/w)*np.sin(th2)
    return J

# --- Covariance update ---
def covariance_update(Sigma_prev:np.ndarray, G_t:np.ndarray, R_t:np.ndarray) -> np.ndarray:
    """
    Update the covariance matrix using the motion model Jacobian and process noise.
    Args:
    - Sigma_prev (np.ndarray): previous covariance matrix
    - G_t (np.ndarray): motion model Jacobian matrix
    - R_t (np.ndarray): process noise covariance matrix
    Returns:
    - Sigma_new (np.ndarray): updated covariance matrix
    """
    return G_t @ Sigma_prev @ G_t.T + R_t

# --- Angle wrapping (helper function) ---
def wrap_angle(a:float) -> float:
    """
    Wrap angle to [-pi, pi)
    Args:
    - a (float): angle in radians
    Returns:
    - (float) wrapped angle in radians within [-pi, pi)
    """
    return (a + np.pi) % (2*np.pi) - np.pi

# --- EKF SLAM Prediction Step ---
def EKF_SLAM_Prediction(mu_prev:np.ndarray, Sigma_prev:np.ndarray, u_t:np.ndarray, R_x:np.ndarray, dt:float) -> tuple:
    """
    Perform the EKF SLAM prediction step.
    Args:
    - mu_prev (np.ndarray): previous mean state vector (robot pose + landmarks)
    - Sigma_prev (np.ndarray): previous covariance matrix
    - u_t (np.ndarray): control input (v, w)
    - R_x (np.ndarray): process noise covariance matrix for the robot pose
    - dt (float): time step
    Returns:
    - mu_bar (np.array): predicted mean state vector (robot pose + landmarks)
    - Sigma_bar (np.ndarray): predicted covariance matrix
    """
    n = mu_prev.size
    Fx = Fx_embed(n)
    # Compute motion increment
    inc = motion_increment(mu_prev[2], u_t, dt)
    # Predict mean
    mu_bar = mu_prev.copy()
    mu_bar[:3] = mu_prev[:3] + inc
    mu_bar[2] = wrap_angle(mu_bar[2])
    # Compute covariance
    Gt = np.eye(n) + Fx.T @ G_inner(mu_prev[2], u_t, dt) @ Fx
    Rt = Fx.T @ R_x @ Fx
    # Predict covariance
    Sigma_bar = covariance_update(Sigma_prev, Gt, Rt)
    return mu_bar, Sigma_bar

# --- Initialization from a range–bearing observation ---
def init_landmark_from_observation(mu:np.ndarray, seen_mask:np.ndarray, j:int, z:np.ndarray) -> tuple:
    """
    If landmark j has never been seen, initialize it from the current robot pose and the range-bearing observation z = [r, phi].
    Args:
    - mu (np.ndarray): current mean state vector (robot pose + landmarks)
    - seen_mask (np.ndarray): boolean array indicating which landmarks have been seen
    - j (int): index of the landmark to initialize
    - z (np.ndarray): range-bearing observation [r, phi]
    Returns:
    - mu (np.ndarray): updated mean state vector (robot pose + landmarks)
    - seen_mask (np.ndarray): updated boolean array indicating which landmarks have been seen
    """
    if not seen_mask[j]:
        r, phi = z
        mu[3 + 2*j]     = mu[0] + r * np.cos(phi + mu[2])
        mu[3 + 2*j + 1] = mu[1] + r * np.sin(phi + mu[2])
        seen_mask[j] = True
    return mu, seen_mask

# --- Expected observation ---
def expected_observation(mu:np.ndarray, j:int) -> tuple:
    """
    Compute predicted range-bearing zhat to landmark j.
    Args:
    - mu (np.ndarray): current mean state vector (robot pose + landmarks)
    - j (int): index of the landmark
    Returns:
    - zhat (np.ndarray): predicted range-bearing observation [r, phi]
    - dx, dy (np.ndarray): difference vector from robot to landmark [dx, dy]
    - q (np.ndarray): squared range from robot to landmark
    """
    # Extract robot pose
    x, y, th = mu[:3]
    # Landmark j position
    mx, my = mu[3 + 2 * j:3 + 2 * j + 2]
    dx, dy = mx - x, my - y
    q = dx*dx + dy*dy
    r = np.sqrt(max(q, 1e-12))
    phi = wrap_angle(np.arctan2(dy, dx) - th)
    zhat = np.array([r, phi])
    return zhat, np.array([dx, dy]), q

# --- Compute the Jacobian of the observation model --- 
def H_low(mu: np.ndarray, j: int) -> tuple:
    """
    Compute the 2x5 Jacobian of the observation model.
    Args:
    - mu (np.ndarray): current mean state vector (robot pose + landmarks)
    - j (int): landmark index (0-based)
    Returns:
    - H_small (np.ndarray): (2,5) Jacobian wrt [x, y, theta, mx, my]
    - zhat (np.ndarray): (2,) expected observation [range, bearing]
    """
    zhat, delta, q = expected_observation(mu, j)
    dx, dy = delta
    r = zhat[0]
    q = max(q, 1e-12)  # guard
    H_small = (1.0/q) * np.array([
        [-r*dx,  -r*dy,   0.0,  r*dx,  r*dy],
        [  dy,    -dx,   -q,    -dy,    dx]
    ])
    return H_small, zhat

# --- Auxiliary matrix to map into full state size ---
def Fxj_embed(n:int, j:int) -> np.ndarray:
    """
    Create the auxiliary matrix Fxj to embed 5x5 matrices into the state vector of size n.
    Args:
    - n (int): size of the full state (robot + landmarks)
    - j (int): landmark index (0-based)
    Returns:
    - Fxj (np.ndarray): (5,n) matrix to map 5x5 into full state size
    """
    Fxj = np.zeros((5, n))
    Fxj[:3,:3] = np.eye(3)
    Fxj[3, 3+2*j]   = 1.0
    Fxj[4, 3+2*j+1] = 1.0
    return Fxj

# --- Full Jacobian of the observation model ---
def H_full(mu: np.ndarray, j: int) -> tuple:
    """
    Expand H_low into full state size using Fxj_embed.
    Args:
    - mu (np.ndarray): current mean state vector (robot pose + landmarks)
    - j (int): landmark index (0-based)
    Returns:
    - H_i (np.ndarray): (2,n) Jacobian wrt full state vector
    - zhat (np.ndarray): (2,) expected observation [range, bearing]
    """
    n = mu.size
    H_small, zhat = H_low(mu, j)
    Fxj = Fxj_embed(n, j)
    H_i = H_small @ Fxj
    return H_i, zhat


# --- Innovation ---
def innovation(z: np.ndarray, zhat: np.ndarray) -> np.ndarray:
    """
    Innovation, the difference between actual and expected observation.
    Args:
    - z (np.ndarray): actual observation [r, phi]
    - zhat (np.ndarray): expected observation [r, phi]
    Returns:
    - v (np.ndarray): innovation difference [dr, dphi] with bearing wrapped to (-pi, pi]
    """
    return np.array([z[0] - zhat[0], wrap_angle(z[1] - zhat[1])])

# --- EKF SLAM Correction Step ---
def EKF_SLAM_Correction(mu_bar: np.ndarray, Sigma_bar: np.ndarray, z_list: list, c_list: list, Q: np.ndarray, seen_mask: np.ndarray) -> tuple:
    """
    EKF-SLAM correction step.
    Args:
    - mu_bar (np.ndarray): predicted mean state vector (robot pose + landmarks)
    - Sigma_bar (np.ndarray): predicted covariance matrix
    - z_list (list): list of range-bearing observations [r, phi]
    - c_list (list): list of landmark indices corresponding to z_list (0-based)
    - Q (np.ndarray): observation noise covariance matrix
    - seen_mask (np.ndarray): boolean array indicating which landmarks have been seen
    Returns:
    - mu (np.ndarray): updated mean state vector (robot pose + landmarks)
    - Sigma (np.ndarray): updated covariance matrix
    - seen_mask (np.ndarray): updated boolean array indicating which landmarks have been seen
    """
    mu    = mu_bar.copy()
    Sigma = Sigma_bar.copy()
    I     = np.eye(mu.size)
    # Process each observation
    for z, j in zip(z_list, c_list):
        # Initialize unseen landmarks
        mu, seen_mask = init_landmark_from_observation(mu, seen_mask, j, z)
        # Expected observation and Jacobians
        H_small, zhat = H_low(mu, j)
        # Full-state Jacobian H_i (2xn) via Fxj
        n = mu.size
        Fxj = Fxj_embed(n, j)
        H_i = H_small @ Fxj
        # Kalman gain
        S = H_i @ Sigma @ H_i.T + Q
        v = innovation(z, zhat)
        K = Sigma @ H_i.T @ np.linalg.inv(S)
        # Update state and covariance
        mu    = mu + K @ v
        mu[2] = wrap_angle(mu[2])     # normalize heading
        Sigma = (I - K @ H_i) @ Sigma
    return mu, Sigma, seen_mask

