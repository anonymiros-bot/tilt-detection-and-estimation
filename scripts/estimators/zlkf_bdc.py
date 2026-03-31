import numpy as np
import scipy as scp

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar, Type

from estimators.lkf import LKF
from estimators.zlkf import ZLKF

class ZLKF_BDC(LKF):

    # the gravitational acceleration vector
    g = 9.81
    name = "Z-LKF-BDC"
    name_long = "Linear Kalman Filter with 2nd order mass point model, and position and z-axis measurements, block-diagonal covariance of process noise"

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

    # The input measurements are:
    # p (position vector)
    # d_T (direction of thrust)
    nz = 5 # however, the actual measurement vector (in the KF sense) is five-dimensional
    meas_desc = (
            "p_x", "p_y", "p_z",
            "d_Tx", "d_Ty", "d_Tz",
            )

    pickleable = True
    is_bdc = True
    has_acceleration = True

    @dataclass
    class Parameters:
        # --- state initialization noise ---
        sigma_p0: float
        sigma_v0: float
        sigma_a0: float

        # --- process noise covariance terms ---
        sigma_pp: float
        sigma_pv: float
        sigma_pa: float
        sigma_vv: float
        sigma_va: float
        sigma_aa: float

        # --- measurement noise ---
        sigma_p_i: float
        sigma_d_T_i: float

        # --- class-level constants ---
        lb_min: ClassVar[float] = 1e-4
        ub_max: ClassVar[float] = 1e4
        lb: ClassVar[np.ndarray] = lb_min * np.ones((11,))
        ub: ClassVar[np.ndarray] = ub_max * np.ones((11,))

        initializable_from: ClassVar[Type] = ZLKF

        @classmethod
        def param_desc(cls):
            return [f.name for f in fields(cls)]

        @classmethod
        def from_vec(cls, vec: np.ndarray):
            if len(vec) != len(fields(cls)):
                raise ValueError(f"Expected {len(fields(cls))} parameters, got {len(vec)}")
            return cls(*vec)

        @classmethod
        def from_anal(cls, vec: np.ndarray, dt):
            anal_filt_class = cls.initializable_from
            anal_filt = anal_filt_class()
            anal_params = anal_filt_class.Parameters.from_vec(vec)
            anal_filt.set_parameters(anal_params)
            anal_Q = anal_filt.get_Q(dt)

            sigma_p0 = anal_params.sigma_p0
            sigma_v0 = anal_params.sigma_v0
            sigma_a0 = anal_params.sigma_a0
            sigma_p_i = anal_params.sigma_p_i
            sigma_d_T_i = anal_params.sigma_d_T_i

            # self.Q[0:3, 0:3] = np.eye(3) * params.sigma_pp**2
            sigma_pp = np.sqrt(anal_Q[0, 0])
            # self.Q[3:6, 3:6] = np.eye(3) * params.sigma_vv**2
            sigma_vv = np.sqrt(anal_Q[3, 3])
            # self.Q[6:9, 6:9] = np.eye(3) * params.sigma_aa**2
            sigma_aa = np.sqrt(anal_Q[6, 6])

            # the position-velocity covariances
            # self.Q[0:3, 3:6] = np.eye(3) * params.sigma_pv**2
            # self.Q[3:6, 0:3] = np.eye(3) * params.sigma_pv**2
            sigma_pv = np.sqrt(anal_Q[0, 3])

            # the position-acceleration covariances
            # self.Q[0:3, 6:9] = np.eye(3) * params.sigma_pa**2
            # self.Q[6:9, 0:3] = np.eye(3) * params.sigma_pa**2
            sigma_pa = np.sqrt(anal_Q[0, 6])

            # the velocity-acceleration covariances
            # self.Q[3:6, 6:9] = np.eye(3) * params.sigma_va**2
            # self.Q[6:9, 3:6] = np.eye(3) * params.sigma_va**2
            sigma_va = np.sqrt(anal_Q[3, 6])
            return cls(
                    sigma_p0=sigma_p0,
                    sigma_v0=sigma_v0,
                    sigma_a0=sigma_a0,
                    sigma_pp=sigma_pp,
                    sigma_pv=sigma_pv,
                    sigma_pa=sigma_pa,
                    sigma_vv=sigma_vv,
                    sigma_va=sigma_va,
                    sigma_aa=sigma_aa,
                    sigma_p_i=sigma_p_i,
                    sigma_d_T_i=sigma_d_T_i
                    )

        def to_vec(self):
            return np.array([getattr(self, f.name) for f in fields(self)])

        def get_P0(self):
            P0 = np.eye(ZLKF_BDC.nx)
            P0[0:3, 0:3] *= self.sigma_p0**2
            P0[3:6, 3:6] *= self.sigma_v0**2
            P0[6:9, 6:9] *= self.sigma_a0**2
            return P0


    def __init__(self, default_dt = 0.04, params = None):
        super().__init__(nx=self.nx, state_desc=self.state_desc, nz=self.nz, meas_desc=self.meas_desc, get_A=self.get_A, H=np.empty((0,)))

        if params is not None:
            self.set_parameters(params)

        # The input vector is:
        # a_g (gravity acceleration vector)

        # The measurement vector is:
        # p (position vector)
        # d_T = a_T/||a_T|| (direction of the thrust acceleration vector)

        # for the measurement of the thrust acceleration subspace,
        # the constrained states correspond to the thrust acceleration states
        constrained_states = np.zeros((self.nx,))
        constrained_states[6:9] = 1
        self.M = self.constraint_transform(constrained_states)

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        # the process noise covariance matrix
        self.Q = np.zeros((self.nx, self.nx))
        # the main diagonal
        self.Q[0:3, 0:3] = np.eye(3) * params.sigma_pp**2
        self.Q[3:6, 3:6] = np.eye(3) * params.sigma_vv**2
        self.Q[6:9, 6:9] = np.eye(3) * params.sigma_aa**2

        # the position-velocity covariances
        self.Q[0:3, 3:6] = np.eye(3) * params.sigma_pv**2
        self.Q[3:6, 0:3] = np.eye(3) * params.sigma_pv**2

        # the position-acceleration covariances
        self.Q[0:3, 6:9] = np.eye(3) * params.sigma_pa**2
        self.Q[6:9, 0:3] = np.eye(3) * params.sigma_pa**2

        # the velocity-acceleration covariances
        self.Q[3:6, 6:9] = np.eye(3) * params.sigma_va**2
        self.Q[6:9, 3:6] = np.eye(3) * params.sigma_va**2

        # the position measurement noise covariance matrix
        self.R_p_i = params.sigma_p_i**2 * np.eye(3)
        # the acceleration direction vector perpendicular measurement noise covariance matrix
        self.R_d_T_i = params.sigma_d_T_i**2 * np.eye(3)

# #} end of def set_parameters(self, params):

    def constraint_transform(self, constrained_states):
        cs = constrained_states > 0
        n = cs.shape[0]
        c = np.sum(cs)
        M = np.zeros((c, n))
        M[:, cs] = np.eye(c)
        return M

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
        return self.Q # just ignore dt I guess

    def get_z_R_H(self, position, d_T):
        N = scp.linalg.null_space(d_T.T)

        z_o = N.T @ np.array(([0], [0], [-self.g]))
        z = np.vstack((position, z_o))

        R = np.zeros((self.nz, self.nz))
        R[:3, :3] = self.R_p_i
        R[3:6, 3:6] = N.T @ self.R_d_T_i @ N

        # the first three elements of the measurement vector are simply position
        H = np.zeros((self.nz, self.nx))
        H[:3, :3] = np.eye(3)
        H[3:, 6:] = N.T

        return z, R, H
    
    def predict(self, x, P, dt):
        Q = self.get_Q(dt)
        return super().predict_impl(x, P, Q, dt)
    
    def correct(self, x, P, position, d_T):
        z, R, H = self.get_z_R_H(position, d_T)
        self.H = H
        return super().correct_impl(x, P, z, R)

