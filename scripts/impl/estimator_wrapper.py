import numpy as np
from scipy.spatial.transform import Rotation as Rot
from collections import deque

from impl.utils import *

class EstimatorWrapper:

    def __init__(self, estimator):
        self.estimator = estimator

        if type(self.estimator) in (MPMHE, SE3MHE):
            self.measurements = deque(maxlen=estimator.horizon_length)
        self.state_initialized = False

    def reset(self):

        if type(self.estimator) in (MPMHE, SE3MHE):
            self.measurements.clear()
            self.estimator.reset()
        self.state_initialized = False

    def update(self, meas, dt):
        pos = np.array(meas.position)[:, np.newaxis]
        vel = np.array(meas.velocity)[:, np.newaxis]
        acc = np.array(meas.acceleration)[:, np.newaxis]
        att_mat = meas.rotation_matrix
        z_dir = meas.rotation_matrix @ np.array((0,0,1))[:, np.newaxis]
        att_vec = np.array(Rot.from_matrix(att_mat).as_euler("zyx"))[:, np.newaxis]
        quaternion = Rot.from_matrix(meas.rotation_matrix).as_quat(canonical=True, scalar_first=False)[:, np.newaxis]

        if not self.state_initialized:
            self.x = np.zeros((self.estimator.nx,1))
            self.x[0:3] = pos
            # self.x[3:6] = vel
            # self.x[6:9] = acc
            self.P = self.estimator.params.get_P0()
            self.state_initialized = True

        etype = type(self.estimator)
        if etype is TBUKF:
            self.x, self.P = self.estimator.predict(self.x, self.P, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos, att_vec)
        elif etype is TBEKF:
            self.x, self.P = self.estimator.predict(self.x, self.P, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos, att_vec)
        elif etype in [EKF_tilt, EKF_tilt_BDC]:
            self.x, self.P = self.estimator.predict(self.x, self.P, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos, quaternion)
        elif etype is ZLKF or etype is ZLKF_BDC:
            self.x, self.P = self.estimator.predict(self.x, self.P, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos, z_dir)
        elif etype in [MPLKF, MPLKF_BDC, MP1LKF, MP1LKF_BDC]:
            self.x, self.P = self.estimator.predict(self.x, self.P, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos)
        elif etype is PoseKF:
            self.x, self.P = self.estimator.predict(self.x, self.P, att_mat, dt)
            self.x, self.P = self.estimator.correct(self.x, self.P, pos)
        elif etype is MPMHE:
            self.measurements.append(((pos, dt)))
            self.x = self.estimator.update(self.measurements)
        elif etype is SE3MHE:
            self.measurements.append(((pos, z_dir, dt)))
            self.x = self.estimator.update(self.measurements)
        else:
            print(f"Unknown estimator type {etype}")
            exit(1)
        return self.x, self.P

    def has_acceleration(self):
        return self.estimator.has_acceleration()
    
    def state_description(self):
        return self.estimator.state_description()
