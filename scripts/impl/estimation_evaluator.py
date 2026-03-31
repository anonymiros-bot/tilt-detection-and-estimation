import numpy as np
from scipy.spatial.transform import Rotation as R
import pandas as pd
import os
from joblib import Parallel, delayed
import time
from scipy import signal
import linear_operator

from impl.estimator_wrapper import EstimatorWrapper
from impl.utils import params_from_log_scale


class EstimationEvaluator:

    def __init__(self, EstimatorClass, config, gt_states, observations):
        # self.n_envs = config['environment_configuration']['num_envs']
        self.n_envs = gt_states.shape[0]
        self.ep_len = gt_states.shape[1]
        self.est_step = config['observation_space']['downsample_step']
        self.parallel_jobs = config['observation_space']['parallel_jobs']
        if self.parallel_jobs is None or self.parallel_jobs <= 0:
            self.parallel_jobs = os.cpu_count()
        observation_dt = config['observation_space']['dt']


        self.loss_regularization = config["tuning"]["loss"]["regularize"]
        self.loss_regularization_weight = config["tuning"]['loss']['regularization_weight']
        self.logarithmic_scaling = config["tuning"]["logarithmic_scaling"]
        self.loss_use_posvelacc = config["tuning"]["loss"]["use_posvelacc"]
        if self.loss_use_posvelacc and not EstimatorClass.has_acceleration:
            print(f"Estimator {EstimatorClass.name} does not have acceleration state, yet you requested to use the posvelacc loss! Using posvel loss instead!")
            self.loss_use_posvelacc = False

        self.est_dt = self.est_step*observation_dt
        self.est_its = int(np.ceil(self.ep_len / self.est_step))
        self.EstimatorClass = EstimatorClass
        self.gt_states = gt_states
        self.observations = observations

        self.estimator = self.EstimatorClass(default_dt = self.est_dt)
        self.est_states = np.zeros((self.n_envs, self.est_its, self.estimator.nx))

        # initialize an estimator and a wrapper for each thread
        self.estimator_wrappers = list()
        for _ in range(self.n_envs):
            self.estimator_wrappers.append(EstimatorWrapper(self.estimator))

    def __call__(self, params_vec_raw):
        print(f"params_vec_raw: {params_vec_raw}")
        if self.logarithmic_scaling:
            params_vec = params_from_log_scale(params_vec_raw)
        else:
            params_vec = params_vec_raw
        print(f"Evaluating {self.EstimatorClass.name} with params_vec:\n{self.EstimatorClass.Parameters.param_desc()}\n{params_vec}")

        self.estimator.set_parameters(self.EstimatorClass.Parameters(*params_vec))

        mae = self.eval()
        loss = mae
        if self.loss_regularization is not None:
            regularization = self.loss_regularization_weight * np.sqrt(np.linalg.norm(params_vec_raw - np.zeros_like(params_vec_raw)))
            loss = mae + regularization
            print(f"Regularized loss: {mae} + {regularization} = {loss}.")
        return loss

    def eval(self):
        t = time.time()
        # with np.printoptions(precision=3, edgeitems=30, linewidth=100000):
        #     print(f"Q matrix:\n{self.estimator.get_Q(self.est_dt)}")
        for it in range(self.n_envs):
            self.estimator_wrappers[it].reset()

        # Default to sequential evaluation (mainly for MHE that cannot be pickled, so can't easily be parallelized)
        njobs = 1
        # Enable parallel evaluation if applicable
        if self.parallel_jobs > 1:
            if self.EstimatorClass.pickleable:
                njobs = self.parallel_jobs
                print(f"Using {njobs} number of jobs for evaluation.")
            else:
                print(f"Warning: estimator {self.EstimatorClass.name} is not pickleable, cannot parallelize, using sequential evaluation")

        # run the evaluation
        try:
            self.est_states = np.array(Parallel(n_jobs=njobs)(delayed(self.eval_ests_traj)(self.estimator_wrappers[it], it) for it in range(self.n_envs)))
        except (np.linalg.LinAlgError, linear_operator.utils.errors.NanError) as _:
            return 1e6

        elapsed = time.time() - t
        avg_traj_dur_ms = 1000 * elapsed / self.n_envs
        avg_step_dur_us = 1000 * avg_traj_dur_ms / self.est_its

        mae = self.calc_error_mae(use_posvelacc=self.loss_use_posvelacc)
        print(f"Evaluation duration: {elapsed:.1f}s ({avg_traj_dur_ms:.1f}ms per trajectory, {avg_step_dur_us:.1f}us per step), MAE: {mae}.")
        return mae

    def eval_ests_traj(self, estimator_wrapper, traj_id):
        cur_est_states = np.zeros((self.est_its, estimator_wrapper.estimator.nx))
        max_it = 0
        for it in range(0, self.est_its):
            obs = self.observations[traj_id, self.est_step*it, :]
            if np.any(np.isnan(obs)):
                break
            max_it = it
            cur_est_states[it, :] = EstimationEvaluator.estimation_function(obs, estimator_wrapper, self.est_dt)
        cur_est_states[max_it:, :] = np.nan
        return cur_est_states

    def calc_error_mae(self, use_posvelacc: bool = False):
        mae_sum = 0
        valid_count = 0
        for traj_id in range(self.n_envs):
            if use_posvelacc:
                gt_x = self.gt_states[traj_id,::self.est_step,0:9]
                est_x = self.est_states[traj_id,:,0:9]
            else:
                gt_x = self.gt_states[traj_id,::self.est_step,0:6]
                est_x = self.est_states[traj_id,:,0:6]
            rmses = np.linalg.norm(gt_x - est_x, axis=1)
            valid_mask = np.logical_not(np.isnan(rmses))
            valid_count += np.sum(valid_mask)
            mae_sum += np.sum(rmses[valid_mask])
        return mae_sum / float(valid_count)

    @staticmethod
    def calc_delay(x, y):
        correlation = signal.correlate(x - np.mean(x), y - np.mean(y), mode="full")
        lags = signal.correlation_lags(len(x), len(y), mode="full")
        lag = lags[np.argmax(correlation)]
        # import matplotlib.pyplot as plt
        # plt.plot(x)
        # plt.plot(y)
        # plt.show()
        # plt.plot(correlation)
        # plt.show()
        # plt.plot(lags)
        # plt.show()
        return lag

    def calc_pos_delay(self):
        lag_sum = 0
        for traj_id in range(self.n_envs):
            for it in range(3):
                gt = self.gt_states[traj_id,::self.est_step, it]
                est = self.est_states[traj_id, :, it]
                lag = EstimationEvaluator.calc_delay(est, gt)
                lag_sum += lag
        return lag_sum / float(self.n_envs) / 3.0 * self.est_dt

    def calc_vel_delay(self):
        lag_sum = 0
        for traj_id in range(self.n_envs):
            for it in range(3):
                gt = self.gt_states[traj_id,::self.est_step, 3+it]
                est = self.est_states[traj_id, :, 3+it]
                lag = EstimationEvaluator.calc_delay(est, gt)
                lag_sum += lag
        return lag_sum / float(self.n_envs) / 3.0 * self.est_dt

    def calc_tot_delay(self):
        lag_sum = 0
        for traj_id in range(self.n_envs):
            for it in range(6):
                gt = self.gt_states[traj_id,::self.est_step, it]
                est = self.est_states[traj_id, :, it]
                lag = EstimationEvaluator.calc_delay(est, gt)
                lag_sum += lag
        return lag_sum / float(self.n_envs) / 6.0 * self.est_dt

    class Measurement():
        position = None
        velocity = None
        acceleration = None
        rotation_matrix = None
        attitude_rate = None


    @staticmethod
    def get_measurement(obs):
        meas = EstimationEvaluator.Measurement()
        meas.position = obs[0:3]
        meas.velocity = obs[3:6]
        meas.acceleration = obs[6:9]
        # both Eigen and Scipy assume the scalar-last quaternion order - see
        # https://eigen.tuxfamily.org/dox/classEigen_1_1QuaternionBase.html#ae61294790c0cc308d3f69690a657672c
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html
        meas.rotation_matrix = R.from_quat(obs[9:13]).as_matrix()
        meas.attitude_rate = obs[13:16]
        return meas


    @staticmethod
    def estimation_function(obs, estimator_wrapper, dt):
        meas = EstimationEvaluator.get_measurement(obs)
        estimator_wrapper.update(meas, dt)
        return estimator_wrapper.x.flatten()
