import numpy as np
from estimators.ukf import UKF
from estimators.tbekf import TBEKF

class TBUKF(UKF):

    m = 3.0 # mass of the UAV
    g = 9.81 # gravitational acceleration

    name = "TB-UKF"
    name_long = "Unscented Kalman Filter with 1st order UAV dynamics model, and position and Tait-Brian orientation measurements"

    # The state vector is:
    # p (position vector)
    # v (velocity vector)
    # phi (roll)
    # theta (pitch)
    # psi (yaw rate)
    # dphi (roll rate)
    # dtheta (pitch rate)
    # dpsi (yaw)
    # T (collective thrust)
    nx = 13
    state_desc = (
            "p_x", "p_y", "p_z",
            "v_x", "v_y", "v_z",
            "phi", "theta", "psi",
            "dphi", "dtheta", "dpsi",
            "T",
            )

    # The measurement vector is:
    # p (position vector)
    # phi (roll)
    # theta (pitch)
    # psi (yaw)
    nz = 6
    meas_desc = (
            "p_x", "p_y", "p_z",
            "phi", "theta", "psi",
            )

    pickleable = True
    is_ukf = True

    class Parameters:
        lb = 1e-4 * np.ones((11,))
        ub = 1e4 * np.ones((11,))

        param_desc = (
                "sigma_p0",
                "sigma_v0",
                "sigma_att0",
                "sigma_omega0",
                "sigma_T0",
                "sigma_p",
                "sigma_v",
                "sigma_att",
                "sigma_omega",
                "sigma_T",
                "sigma_att_i",
                )

        initializable_from = TBEKF

        def __init__(self, sigma_p0=0, sigma_v0=0, sigma_att0=0, sigma_omega0=0, sigma_T0=0, sigma_p=0, sigma_v=0, sigma_att=0, sigma_omega=0, sigma_T=0, sigma_att_i=0):
            # initial value of the position uncertainty
            self.sigma_p0 = sigma_p0
            # initial value of the velocity uncertainty
            self.sigma_v0 = sigma_v0
            # initial value of the attitude uncertainty
            self.sigma_att0 = sigma_att0
            # initial value of the attitude rate uncertainty
            self.sigma_omega0 = sigma_omega0
            # initial value of the thrurst uncertainty
            self.sigma_T0 = sigma_T0
            # position process noise
            self.sigma_p = sigma_p
            # velocity process noise
            self.sigma_v = sigma_v
            # attitude process noise
            self.sigma_att = sigma_att
            # attitude rate process noise
            self.sigma_omega = sigma_omega
            # thrurst process noise
            self.sigma_T = sigma_T
            # measurement noise of position
            self.sigma_p_i = 0.1
            # measurement noise of attitude
            self.sigma_att_i = sigma_att_i

        @staticmethod
        def from_vec(vec: np.matrix):
            ret = TBUKF.Parameters()
            ret.sigma_p0 = vec[0, 0]
            ret.sigma_v0 = vec[0, 1]
            ret.sigma_att0 = vec[0, 2]
            ret.sigma_omega0 = vec[0, 3]
            ret.sigma_T0 = vec[0, 4]
            ret.sigma_p = vec[0, 5]
            ret.sigma_v = vec[0, 6]
            ret.sigma_att = vec[0, 7]
            ret.sigma_omega = vec[0, 8]
            ret.sigma_T = vec[0, 9]
            ret.sigma_att_i = vec[0, 10]
            return ret

        @staticmethod
        def from_ekf(vec: np.matrix):
            # n this case, the parameters are the same
            return TBUKF.Parameters.from_vec(vec)

        def to_vec(self):
            return np.matrix((
                self.sigma_p0,
                self.sigma_v0,
                self.sigma_att0,
                self.sigma_omega0,
                self.sigma_T0,
                self.sigma_p,
                self.sigma_v,
                self.sigma_att,
                self.sigma_omega,
                self.sigma_T,
                self.sigma_att_i))

        def get_P0(self):
            P0 = np.eye(TBUKF.nx)
            P0[0:3, 0:3] *= self.sigma_p0**2
            P0[3:6, 3:6] *= self.sigma_v0**2
            P0[6:9, 6:9] *= self.sigma_att0**2
            P0[9:12, 9:12] *= self.sigma_omega0
            P0[12, 12] *= self.sigma_T0
            return P0


    def __init__(self, default_dt = 0.04, params = Parameters(), alpha = 1e-3, kappa = 1, beta = 2):
        super().__init__(self.nx, self.state_desc, self.nz, self.meas_desc, self.transition_model, self.observation_model, alpha, kappa, beta, has_acceleration=False)

        self.set_parameters(params)

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        # the process noise covariance matrix
        self.Q = np.eye(self.nx)
        self.Q[0:3, 0:3] *= params.sigma_p**2
        self.Q[3:6, 3:6] *= params.sigma_v**2
        self.Q[6:9, 6:9] *= params.sigma_att**2
        self.Q[9:12, 9:12] *= params.sigma_omega**2
        self.Q[12, 12] *= params.sigma_T**2

        # the measurement noise covariance matrix
        self.R = np.eye(self.nz)
        self.R[0:3, 0:3] *= params.sigma_p_i**2
        self.R[3:6, 3:6] *= params.sigma_att_i**2

# #} end of def set_parameters(self, params):

    def get_Q(self, dt):
        # Q_mass = np.zeros((9, 3))
        # Q_mass[:3, :3] = 1/6.0 * dt**3 * np.eye(3)
        # Q_mass[3:6, :3] = 0.5 * dt**2 * np.eye(3)
        # Q_mass[6:9, :3] = dt * np.eye(3)
        # return Q_mass @ self.Q_j @ Q_mass.T
        return dt * self.Q

    def transition_model(self, x, dt):
        # the None is to force numpy bullshit to return a column vector, ignore it
        p = x[:3]
        v = x[3:6]
        att = x[6:9]
        att_rate = x[9:12]
        T = x[12]

        a = np.zeros((3, 1))
        phi = att[0]
        theta = att[1]
        psi = att[2]
        a[0] = T / self.m * ( np.cos(psi) * np.sin(theta) * np.cos(phi) + np.sin(psi) * np.sin(phi) )
        a[1] = T / self.m * ( np.sin(psi) * np.sin(theta) * np.cos(phi) + np.cos(psi) * np.sin(phi) )
        a[2] = T / self.m * ( np.cos(theta) * np.cos(phi) ) - self.g

        ret_x = np.zeros_like(x)
        ret_x[:3] = p + dt * v
        ret_x[3:6] = v + dt * a
        ret_x[6:9] = att + dt * att_rate
        ret_x[9:12] = att_rate
        ret_x[12] = T
        return ret_x

    def observation_model(self, x):
        p = x[:3]
        att = x[6:9]
        z = np.vstack((p, att))
        return z

    def predict(self, x, P, dt):
        return super().predict_impl(x, P, self.get_Q(dt), dt)

    def correct(self, x, P, pos, att_vec):
        z = np.vstack((pos, att_vec))
        return super().correct_impl(x, P, z, self.R)
