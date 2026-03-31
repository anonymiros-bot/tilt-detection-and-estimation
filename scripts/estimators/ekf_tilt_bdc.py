import numpy as np

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar

from estimators.lkf import LKF

from scipy.spatial.transform import Rotation as Rot

class EKF_tilt_BDC(LKF):

    g = 9.81

    name = "MEKF-tilt-BDC"
    name_long = "Multiplicative Extended Kalman Filter with 1st order UAV dynamics model, and position and orientation measurements, block-diagonal covariance of process noise"

    # The nominal state vector is:
    # p (position vector)
    # v (velocity vector)
    # q (orientation quaternion)
    # T (collective thrust)
    nx = 11
    state_desc = (
            "p_x", "p_y", "p_z",
            "v_x", "v_y", "v_z",
            "q_x", "q_y", "q_z", "q_w",
            "T",
            )

    # The error state vector is:
    # pe (position error vector)
    # ve (velocity error vector, dim=3!)
    # qe (orientation quaternion error)
    # Te (collective thrust error)
    ne = 10

    # The measurement vector is:
    # p (position vector)
    # q (orientation quaterion)
    nz = 6
    meas_desc = (
            "p_x", "p_y", "p_z",
            "q_x", "q_y", "q_z", "q_w",
            )
    H = np.zeros((nz, ne))
    H[0:3, 0:3] = np.eye(3)     # position error
    H[3:6, 6:9] = np.eye(3)     # quaternion error

    pickleable = True
    has_acceleration = False

    @dataclass
    class Parameters:
        # --- state initialization noise ---
        sigma_pe0: float
        sigma_ve0: float
        sigma_qe0: float
        sigma_Te0: float

        # --- process noise covariance terms ---
        sigma_pp: float
        sigma_pv: float
        sigma_pq: float
        sigma_pT: float
        sigma_vv: float
        sigma_vq: float
        sigma_vT: float
        sigma_qq: float
        sigma_qT: float
        sigma_TT: float

        # --- measurement noise ---
        sigma_p_i: float
        sigma_qe_i: float

        lb_min: ClassVar[float] = 1e-4
        ub_max: ClassVar[float] = 1e4
        lb: ClassVar[np.ndarray] = lb_min * np.ones((16,))
        ub: ClassVar[np.ndarray] = ub_max * np.ones((16,))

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
            P0 = np.eye(EKF_tilt_BDC.ne)
            P0[0:3, 0:3] *= self.sigma_pe0**2
            P0[3:6, 3:6] *= self.sigma_ve0**2
            P0[6:9, 6:9] *= self.sigma_qe0**2
            P0[9, 9] *= self.sigma_Te0**2
            return P0


    def __init__(self, default_dt = 0.04, params = None):
        super().__init__(self.nx, self.state_desc, self.nz, self.meas_desc, self.get_A, self.H)

        if params is not None:
            self.set_parameters(params)

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        # the process noise covariance matrix
        self.Q = np.zeros((self.ne, self.ne))
        # the main diagonal
        self.Q[0:3, 0:3] = np.eye(3) * params.sigma_pp**2
        self.Q[3:6, 3:6] = np.eye(3) * params.sigma_vv**2
        self.Q[6:9, 6:9] = np.eye(3) * params.sigma_qq**2
        self.Q[9, 9] = params.sigma_TT**2

        # the position-velocity covariances
        self.Q[0:3, 3:6] = np.eye(3) * params.sigma_pv**2
        self.Q[3:6, 0:3] = np.eye(3) * params.sigma_pv**2

        # the position-quaternion covariances
        self.Q[0:3, 6:9] = np.eye(3) * params.sigma_pq**2
        self.Q[6:9, 0:3] = np.eye(3) * params.sigma_pq**2

        # the position-thrust covariances
        self.Q[0:3, 9] = params.sigma_pT**2
        self.Q[9, 0:3] = params.sigma_pT**2

        # the velocity-quaternion covariances
        self.Q[3:6, 6:9] = np.eye(3) * params.sigma_vq**2
        self.Q[6:9, 3:6] = np.eye(3) * params.sigma_vq**2

        # the velocity-thrust covariances
        self.Q[3:6, 9] = params.sigma_vT**2
        self.Q[9, 3:6] = params.sigma_vT**2

        # the quaternion-thrust covariances
        self.Q[6:9, 9] = params.sigma_qT**2
        self.Q[9, 6:9] = params.sigma_qT**2

        # the measurement noise covariance matrix
        self.R = np.eye(self.nz)
        self.R[0:3, 0:3] *= params.sigma_p_i**2
        self.R[3:6, 3:6] *= params.sigma_qe_i**2

# #} end of def set_parameters(self, params):

    @staticmethod
    def skew(v):
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

    def get_A(self, dt, x):
        # extract some stuff from the current (nominal) state vector
        q = x[6:10]
        T = x[10]
        
        R = Rot.from_quat(q.flatten(), scalar_first=False).as_matrix()
        e3 = np.array([0., 0., 1.])
        a_thrust = R @ e3 * T

        # set the matrix accordingly
        A = np.eye(self.ne)

        # velocity error to position error
        A[:3, 3:6] = dt * np.eye(3)

        # quaternion error to velocity error
        A[3:6, 6:9] = -dt * self.skew(a_thrust)

        # thrust error to velocity error
        A[3:6, 9] = dt * R @ e3

        # # thrust to velocity
        # A[3, 10] = dt * (2*(qx*qz + qy*qw))
        # A[4, 10] = dt * (2*(qy*qz - qx*qw))
        # A[5, 10] = dt * (1 - 2*(qx*qx + qy*qy))

        # # quaternion to velocity
        # dr_dq = np.array([
        #         [2*qz, 2*qw, 2*qx, 2*qy],
        #         [-2*qw, 2*qz, 2*qy, -2*qx],
        #         [-4*qx, -4*qy, 0, 0],
        #         ])
        # A[3:6, 6:10] = dt * T * dr_dq

        return A

    def predict_nominal(self, x, dt):
        p = x[0:3]
        v = x[3:6]
        q = x[6:10]
        T = x[10]

        R = Rot.from_quat(q.flatten(), scalar_first=False).as_matrix()
        e3 = np.array([0., 0., 1.])[:, np.newaxis]
        a_thrust = R @ e3 * T
        a_gravity = -np.array([0, 0, self.g])[:, np.newaxis]
        a = a_thrust + a_gravity

        p_new = p + dt * v
        v_new = v + dt * a
        q_new = q
        T_new = T

        x_new = np.zeros_like(x)
        x_new[0:3] = p_new
        x_new[3:6] = v_new
        x_new[6:10] = self.normalize_quaternion(q_new)
        x_new[10] = T_new
        return x_new

    def small_angle_quat(self, delta_theta):
        """
        delta_theta: 3x1 small rotation vector
        returns quaternion [qx, qy, qz, qw]
        """
        dq = np.zeros((4, 1))
        dq[0:3] = 0.5 * delta_theta
        dq[3] = 1.0
        return dq / np.linalg.norm(dq)

    def inject_error(self, x, delta_x):
        x[0:3] += delta_x[0:3]
        x[3:6] += delta_x[3:6]
        x[10] += delta_x[9]

        domega = delta_x[6:9]

        dq = self.small_angle_quat(domega)
        x[6:10] = ( Rot.from_quat(dq.flatten(), scalar_first=False) * Rot.from_quat(x[6:10].flatten(), scalar_first=False) ).as_quat()[:, np.newaxis]
        x[6:10] = self.normalize_quaternion(x[6:10])

        return x

    def predict_impl(self, x, P, Q, dt):
        A = self.get_A(dt, x)   # error-state Jacobian
        x = self.predict_nominal(x, dt)
        P = A @ P @ A.T + Q
        return x, P

    def get_Q(self, dt):
        return self.Q

    def normalize_quaternion(self, q):
        norm = np.linalg.norm(q)
        if norm < 1e-6:
            q[0:3] = 0
            q[3] = 1
        else:
            q = q / norm
        return q

    def predict(self, x, P, dt):
        x[6:10] = self.normalize_quaternion(x[6:10])
        x, P = self.predict_impl(x, P, self.get_Q(dt), dt)
        x[6:10] = self.normalize_quaternion(x[6:10])
        return x, P

    def correct_impl(self, x, P, z, R):
        H = self.H
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        dx = K @ z

        # Joseph form (recommended)
        I = np.eye(self.ne)
        P = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T

        return dx, P
    
    def correct(self, x, P, p_meas, q_meas):
        p_est = x[0:3]
        q_est = x[6:10]

        pos_err = p_meas - p_est

        if np.dot(q_meas.flatten(), q_est.flatten()) < 0:
            q_meas = -q_meas
        q_err = Rot.from_quat(q_meas.flatten(), scalar_first=False) * Rot.from_quat(q_est.flatten(), scalar_first=False).inv()
        quat_err = 2 * q_err.as_quat()[0:3, np.newaxis]

        z = np.vstack((pos_err, quat_err))
        dx, P = self.correct_impl(x, P, z, self.R)
        x = self.inject_error(x, dx)
        return x, P

