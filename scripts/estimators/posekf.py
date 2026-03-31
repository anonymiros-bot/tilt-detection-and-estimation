import numpy as np

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar

from estimators.lkf import LKF


# reference:
# Keypoint-Guided Efficient Pose Estimation and Domain Adaptation for Micro Aerial Vehicles
# Y. Zheng, C. Zheng, J. Shen, P. Liu, and S. Zhao*
# IEEE Transactions on Robotics
# Accepted in May 2024
class PoseKF(LKF):

    # the gravitational acceleration vector
    g = 9.81
    name = "Pose-EKF"

    name_long = "Extended Kalman Filter with 1st order UAV dynamics model, position measurements, and observed orientations injected directly to the system model"

    # The state vector is:
    # p (position vector)
    # v (velocity vector)
    nx = 6
    state_desc = (
            "p_x", "p_y", "p_z",
            "v_x", "v_y", "v_z",
            )

    # The measurement vector is:
    # p (position vector)
    nz = 3
    meas_desc = (
            "p_x", "p_y", "p_z",
            )
    H = np.zeros((nz, nx))
    H[:3, :3] = np.eye(3)

    # The "input" vector is:
    # w (thrust acceleration)
    nu = 1
    input_desc = (
            "w",
            )

    pickleable = True
    has_acceleration = False


    @dataclass
    class Parameters:
        # --- state initialization noise ---
        sigma_p0: float
        sigma_v0: float

        # --- process noise covariance terms ---
        sigma_u: float
        sigma_j: float

        # --- measurement noise ---
        sigma_p_i: float

        lb = 1e-4 * np.ones((5,))
        ub = 1e4 * np.ones((5,))

        @classmethod
        def param_desc(cls):
            return [f.name for f in fields(cls)]

        @classmethod
        def from_vec(cls, vec: np.ndarray):
            if len(vec) != len(fields(cls)):
                raise ValueError(f"Expected {len(fields(cls))} parameters, got {len(vec)}")
            return cls(*vec)

        def to_vec(self):
            return np.array([getattr(self, f.name) for f in fields(self)])

        def get_P0(self):
            P0 = np.eye(PoseKF.nx)
            P0[0:3, 0:3] *= self.sigma_p0**2
            P0[3:6, 3:6] *= self.sigma_v0**2
            return P0


    def __init__(self, default_dt = 0.04, params = None):
        super().__init__(nx=self.nx, state_desc=self.state_desc, nz=self.nz, meas_desc=self.meas_desc, get_A=self.get_A, H=self.H)

        if params is not None:
            self.set_parameters(params)

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        # the "input" process noise covariance matrix
        # this is as Q in the paper, but it is incompatible with Gamma @ Q @ Gamma^T (last eq. in (23) in the paper), so it may be wrong
        self.Q_u = params.sigma_u**2 * np.eye(self.nu)

        # trying to fix the weird formulation in the paper, I'm adding jerk here
        self.Q_j = params.sigma_j**2 * np.eye(3)

        # the position measurement noise covariance matrix
        self.R = params.sigma_p_i**2 * np.eye(self.nz)

# #} end of def set_parameters(self, params):

    def get_A(self, dt):
        A = np.eye(self.nx)
        A[:3, 3:6] = dt * np.eye(3)
        return A

    def get_Q(self, att_mat, dt):
        # this is R_o^w @ e_3 in the paper - note that there is an ERROR in the paper where the last row is used instead of the last column!
        z_dir = att_mat[2, :, None]
        B = np.zeros((self.nx, self.nu))
        # the thrust is defined with a negative sign, hence the minus here... but since Gaussian is symmetrical, it doesn't really matter
        B[3:] = -z_dir
        Gamma = dt * B

        B_j = np.zeros((6, 3))
        B_j[:3, :3] = 1/6.0 * dt**3 * np.eye(3)
        B_j[3:6, :3] = 0.5 * dt**2 * np.eye(3)
        # eq. (23) in the paper has an error, so it's hard to guess how it was meant
        # If Q is really from R^6x6, then this formulation would work mathematically.
        # Q = self.Q_u + Gamma @ Gamma.T
        # If Q is not R^6x6, then this formulation may make more sense.
        Q_xu = Gamma @ self.Q_u @ Gamma.T
        Q_xj = B_j @ self.Q_j @ B_j.T
        Q = Q_xu + Q_xj
        # print(f"Q_u: {Q_u}")
        # print(f"Q_j: {Q_j}")
        # print(f"Q: {Q}")
        return Q

    def transition_model(self, x, w, att_mat, dt):
        p = x[:3]
        v = x[3:]
        e3 = np.array(([0],[0],[1]))
        # original formulation assuming the thrust is Gaussian with mean = g
        a = -(-self.g + w) * att_mat @ e3 + -self.g * e3
        # my formulation assuming the thrust is Gaussian with mean selected to keep the UAV at the same height
        # a0 = self.g / att_mat[2, 2]
        # a = -(a0 + w) * att_mat @ e3 + self.g * e3

        ret_x = np.zeros_like(x)
        ret_x[:3] = p + dt * v
        ret_x[3:] = v + dt * a
        return ret_x
    
    def predict(self, x, P, att_mat, dt):
        # this is called Gamma * G * Gamma.T in the paper
        Q = self.get_Q(att_mat, dt)
        # this is called F in the paper
        A = self.get_A(dt)
        # implements x[k+1] = x[k] + delta t * f(x[k], 0) in the paper
        ret_x = self.transition_model(x, 0, att_mat, dt)
        ret_P = A @ P @ A.T + Q
        return ret_x, ret_P

    def correct(self, x, P, pos):
        z = pos
        return super().correct_impl(x, P, z, self.R)
