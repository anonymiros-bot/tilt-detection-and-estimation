import numpy as np

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar

from estimators.lkf import LKF
from estimators.mplkf import MPLKF

class MPLKF_BDC(LKF):

    name = "MP-LKF-BDC"
    name_long = "Linear Kalman Filter with 2nd order mass point model, and position measurements, block-diagonal covariance of process noise"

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

        lb_min: ClassVar[float] = 1e-4
        ub_max: ClassVar[float] = 1e4
        lb: ClassVar[np.ndarray] = lb_min*np.ones((10,))
        ub: ClassVar[np.ndarray] = ub_max*np.ones((10,))

        initializable_from = MPLKF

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

        @classmethod
        def from_anal(cls, vec: np.matrix, dt):
            anal_filt_class = cls.initializable_from
            anal_filt = anal_filt_class()
            anal_params = anal_filt_class.Parameters.from_vec(vec)
            anal_filt.set_parameters(anal_params)
            anal_Q = anal_filt.get_Q(dt)

            sigma_p0 = anal_params.sigma_p0
            sigma_v0 = anal_params.sigma_v0
            sigma_a0 = anal_params.sigma_a0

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
            sigma_p_i = anal_params.sigma_p_i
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
                    sigma_p_i=sigma_p_i
                    )

        def get_P0(self):
            P0 = np.eye(MPLKF_BDC.nx)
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
        return self.Q # just ignore dt I guess


    def predict(self, x, P, dt):
        return super().predict_impl(x, P, self.get_Q(dt), dt)

    
    def correct(self, x, P, position):
        z = position
        return super().correct_impl(x, P, z, self.R)
