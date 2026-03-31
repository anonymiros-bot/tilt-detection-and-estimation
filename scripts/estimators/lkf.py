import numpy as np

class LKF:

    def __init__(self, nx, state_desc, nz, meas_desc, get_A, H):
        self.nx = nx # state-space dimension
        self.state_desc = state_desc
        self.nz = nz # measurement-space dimension
        self.meas_desc = meas_desc
        self.get_A = get_A
        self.H = H

    def state_description(self):
        return self.state_desc

    
    def measurement_description(self):
        return self.meas_desc


    def predict_impl(self, x, P, Q, dt):
        A = self.get_A(dt)
        x = A @ x
        P = A @ P @ A.T + Q
        return x, P

    
    def correct_impl(self, x, P, z, R):
        H = self.H
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        x = x + K @ (z - H @ x)
        P = (np.eye(self.nx) - K @ H) @ P
        return x, P
