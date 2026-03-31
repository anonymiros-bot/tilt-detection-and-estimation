import numpy as np

class UKF:

    def __init__(self, nx, state_desc, nz, meas_desc, transition_model, observation_model, alpha = 1e-3, kappa = 1, beta = 2, has_acceleration = False):
        self.nx = nx # state-space dimension
        self.state_desc = state_desc
        self.nz = nz # measurement-space dimension
        self.meas_desc = meas_desc
        self.nw = 2 * nx + 1 # number of sigma points/weights

        self.transition_model = transition_model
        self.observation_model = observation_model

        self.alpha = alpha
        self.kappa = kappa
        self.beta = beta

        # True iff the state estimate includes acceleration
        self.has_acceleration = has_acceleration

        self.compute_weights()


    def compute_weights(self):
        # initialize lambda
        self.lam = self.alpha * self.alpha * (self.nx + self.kappa) - self.nx

        self.Wm = np.zeros((self.nw, 1))
        self.Wc = np.zeros((self.nw, 1))

        # initialize first terms of the weights
        self.Wm[0] = self.lam / (self.nx + self.lam)
        self.Wc[0] = self.Wm[0] + (1.0 - self.alpha * self.alpha + self.beta)

        # initialize the rest of the weights
        for it in range(1, self.nw):
            self.Wm[it] = (1.0 - self.Wm[0]) / (self.nw - 1.0)
            self.Wc[it] = self.Wm[it]


    def computePaSqrt(self, P):
        # calculate the square root of the covariance matrix using the Cholesky decomposition
        Pa = (self.nx + self.lam) * P
        try:
            L = np.linalg.cholesky(Pa)
        except np.linalg.LinAlgError as e:
            Pa += 1e-3*np.eye(Pa.shape[0])
            L = np.linalg.cholesky(Pa)
        return L


    def computeInverse(self, Pzz):
        # # calculate the inverse using QR decomposition
        # Q, R = np.linalg.qr(Pzz)
        # just use numpy's .inv() - it should work
        return np.linalg.inv(Pzz)
    

    def computeKalmanGain(self, x, inn, Pxz, Pzz):
        Pzz_inv = self.computeInverse(Pzz)
        K = Pxz @ Pzz_inv
        return K


    def computeSigmas(self, x, P):
        # calculate sigma points
        # fill in the middle of the elipsoid
        S = np.zeros((self.nx, self.nw))
        # the None is to force numpy bullshit to return a column vector, ignore it
        S[:, 0, None] = x

        P_sqrt = self.computePaSqrt(P)

        # positive sigma points
        for it in range(self.nx):
            S[:, 1+it, None] = x + P_sqrt[:, it, None]

        # negative sigma points
        for it in range(self.nx):
            S[:, self.nx+1+it, None] = x - P_sqrt[:, it, None]

        return S


    def predict_impl(self, x, P, Q, dt):
        S = self.computeSigmas(x, P)

        # propagate sigmas through the transition model
        X = np.zeros((self.nx, self.nw))
        for it in range(self.nw):
            # the None is to force numpy bullshit to return a column vector, ignore it
            X[:, it, None] = self.transition_model(S[:, it, None], dt)

        # recompute the state vector
        ret_x = np.zeros_like(x)
        for it in range(0, self.nw):
            tmp = 1.0 / self.nw * X[:, it, None]
            # x_t tmp = self.Wm(i) * X.col(i); # why does this now work??
            ret_x += tmp

        # recompute the covariance
        ret_P = np.zeros_like(P)
        for it in range(0, self.nw):
            e = X[:, it, None] - ret_x
            # why doesn't a simple asterisk work here??
            ret_P += np.multiply( self.Wc[it], e @ e.T )
        ret_P += Q

        return ret_x, ret_P

    
    def correct_impl(self, x, P, z, R):
        S = self.computeSigmas(x, P)

        # propagate sigmas through the observation model
        Z_exp = np.zeros((self.nz, self.nw))
        for it in range(0, self.nw):
            Z_exp[:, it, None] = self.observation_model(S[:, it, None])

        # compute expected measurement
        z_exp = np.zeros((self.nz, 1))
        for it in range(0, self.nw):
            z_exp += self.Wm[it] * Z_exp[:, it, None]

        # compute the covariance of measurement
        Pzz = np.zeros((self.nz, self.nz))
        for it in range(0, self.nw):
            e = Z_exp[:, it, None] - z_exp
            Pzz += self.Wc[it] * e @ e.T
        Pzz += R

        # compute cross covariance
        Pxz = np.zeros((self.nx, self.nz))
        for it in range(0, self.nw):
            # why doesn't a simple asterisk work here??
            Pxz += np.multiply( self.Wc[it], (S[:, it, None] - x) @ (Z_exp[:, it, None] - z_exp).T )

        # compute Kalman gain
        inn = (z - z_exp)  # innovation
        K = self.computeKalmanGain(x, inn, Pxz, Pzz)

        # correct
        ret_x = x + K @ inn
        ret_P = P - K @ Pzz @ K.T
        return ret_x, ret_P

