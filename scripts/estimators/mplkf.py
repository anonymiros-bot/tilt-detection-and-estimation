import numpy as np

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar

from estimators.lkf import LKF

class MPLKF(LKF):

    name = "MP-LKF"
    name_long = "Linear Kalman Filter with 2nd order mass point model, and position measurements"

    # The state vector is:
    # p (position vector)
    # v (velocity vector)
    # a (acceleration vector)
    nx = 9
    state_desc = (
            "p_x", "p_y", "p_z",
            "v_x", "v_y", "v_z",
            "a_x", "a_y", "a_z",
            )

    # The measurement vector is:
    # p (position vector)
    nz = 3
    meas_desc = (
            "p_x", "p_y", "p_z",
            )

    H = np.zeros((nz, nx))
    H[:3, :3] = np.eye(3)

    pickleable = True
    is_bdc = False
    has_acceleration = True

    @dataclass
    class Parameters:
        # --- state initialization noise ---
        sigma_p0: float
        sigma_v0: float
        sigma_a0: float

        # --- process noise covariance terms ---
        sigma_j: float

        # --- measurement noise ---
        sigma_p_i: float

        lb_min: ClassVar[float] = 1e-4
        ub_max: ClassVar[float] = 1e4
        lb: ClassVar[np.ndarray] = lb_min*np.ones((5,))
        ub: ClassVar[np.ndarray] = ub_max*np.ones((5,))

        initializable_from = None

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
            P0 = np.eye(MPLKF.nx)
            P0[0:3, 0:3] *= self.sigma_p0**2
            P0[3:6, 3:6] *= self.sigma_v0**2
            P0[6:9, 6:9] *= self.sigma_a0**2
            return P0


    def __init__(self, default_dt = 0.04, params = None):
        super().__init__(self.nx, self.state_desc, self.nz, self.meas_desc, self.get_A, self.H)

        if params is not None:
            self.set_parameters(params)

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        # the jerk process noise covariance matrix
        self.Q_j = params.sigma_j**2 * np.eye(3)

        # the position measurement noise covariance matrix
        self.R = params.sigma_p_i**2 * np.eye(3)

# #} end of def set_parameters(self, params):


    def get_A(self, dt):
        A = np.zeros((self.nx, self.nx))
        A[:3, :3] = np.eye(3)
        A[:3, 3:6] = dt * np.eye(3)
        A[:3, 6:9] = 0.5 * dt**2 * np.eye(3)
        A[3:6, 3:6] = np.eye(3)
        A[3:6, 6:9] = dt * np.eye(3)
        A[6:9, 6:9] = np.eye(3)
        return A


    def get_Q(self, dt):
        # return 0.1 * dt * np.eye(self.nx)
        B_j = np.zeros((9, 3))
        B_j[:3, :3] = 1/6.0 * dt**3 * np.eye(3)
        B_j[3:6, :3] = 0.5 * dt**2 * np.eye(3)
        B_j[6:9, :3] = dt * np.eye(3)
        return B_j @ self.Q_j @ B_j.T


    def predict(self, x, P, dt):
        return super().predict_impl(x, P, self.get_Q(dt), dt)

    
    def correct(self, x, P, position):
        z = position
        return super().correct_impl(x, P, z, self.R)
