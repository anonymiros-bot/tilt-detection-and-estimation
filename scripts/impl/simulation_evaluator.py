import numpy as np
import pandas as pd

csv_head = [
        "p_x",                        # 0
        "p_y",                        # 1
        "p_z",                        # 2
        "v_x",                        # 3
        "v_y",                        # 4
        "v_z",                        # 5
        "a_x",                        # 6
        "a_y",                        # 7
        "a_z",                        # 8
        "q0",                           # 9
        "q1",                           # 10
        "q2",                           # 11
        "q3",                           # 12
        "omega_x",                      # 13
        "omega_y",                      # 14
        "omega_z",                      # 15
        "episode_length",               # 16
        "terminated",                   # 17
        "id",                           # 18
        "target_trajectory_number",     # 19
        "target_trajectory_index",      # 20
        "elements_size",                # 21
        "t_x",
        "t_y",
        "t_z",
        "t_vx",
        "t_vy",
        "t_vz",
        "t_ax",
        "t_ay",
        "t_az",
        ]


# #{ states2pd

def sim_states2pd(states):
    #make df with n_columns len(csv_head) and n_rows number of rows in states
    df = pd.DataFrame(np.zeros((states.shape[0], len(csv_head))), columns=csv_head)
    df['p_x'] = states[:,0]
    df['p_y'] = states[:,1]
    df['p_z'] = states[:,2]
    df['v_x'] = states[:,3]
    df['v_y'] = states[:,4]
    df['v_z'] = states[:,5]
    df['a_x'] = states[:,6]
    df['a_y'] = states[:,7]
    df['a_z'] = states[:,8]
    df['q_x'] = states[:,9]
    df['q_y'] = states[:,10]
    df['q_z'] = states[:,11]
    df['q_w'] = states[:,12]
    df['w_x'] = states[:,13]
    df['w_y'] = states[:,14]
    df['w_z'] = states[:,15]
    # df['ep_len'] = states[:,16]
    # df['terminated'] = states[:,17]
    # df['id'] = states[:,18]
    
    return df

# #} end of states2pd


class SimulationEvaluator:

    # special_environments =
    #     [
    #         SimulationEvaluator.step
    #     ]

    def __init__(self, config):
        self.n_envs = config['environment_configuration']['num_envs']
        print(f"n_envs: {self.n_envs}")
        self.ep_len = config['environment_constants']['max_episode_length']
        print(f"ep_len: {self.ep_len}")


    def eval_envs(self, env):
        obs = env.reset()
        sim_state = env.getSimStates()
        state_len = sim_state.shape[1]
        sim_states = np.zeros((self.n_envs, self.ep_len, state_len))
        observations = np.zeros((self.n_envs, self.ep_len, obs.shape[1]))

        done = np.array([False]*self.n_envs)
        index = 0

        while not done.all() and index < self.ep_len:
            sim_states[:, index, :] = sim_state
            observations[:, index, :] = obs

            action = self.control_function(obs)
            obs, _, done, _ = env.step(action)
            sim_state = env.getSimStates()
            index += 1

        return sim_states, observations


# #{ control_functions

    def frpn(self, obs, eps = 1e-6):

        N = 4.9775
        K = 0.5225
        gain = N + K
        pp_weight = K/N

        pos, vel, tgt_pos, tgt_vel  = obs[0:3], obs[3:6], obs[16:19], obs[19:22]
        delta_p = tgt_pos - pos
        delta_v = tgt_vel - vel

        pnorm = np.linalg.norm(delta_p)
        vnorm = np.linalg.norm(delta_v)
        if vnorm > eps:
            t_go = pnorm / vnorm
        else:
            t_go = 0.0
        acc_lpn = (delta_p + delta_v * t_go) / (t_go * t_go + eps)

        acc_pp = delta_p
        acc_epn = gain*( (1 - pp_weight)*acc_lpn + pp_weight*acc_pp) + delta_v * 0.03

        des_angle = np.arctan2(delta_p[1], delta_p[0])
        
        return np.hstack((acc_epn, des_angle))

    def step(self, obs):
        pass

# #} end of control_functions

    def control_function(self, obs):

        #return np.zeros((obs.shape[0], 4))
        actions = np.zeros((obs.shape[0], 4))
        for it in range(obs.shape[0]):
            # if i < len(special_environments):
            #     actions[i, :] = special_environments[i](self, obs)
            # else:
            actions[it, :] = self.frpn(obs[it, :])

        return actions
