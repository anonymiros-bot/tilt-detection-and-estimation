from acados_template import AcadosModel
from acados_template import AcadosOcpSolver, AcadosOcp
from casadi import SX, vertcat
import numpy as np

from dataclasses import dataclass
from dataclasses import fields
from typing import ClassVar

from impl.acados_utils import AcadosStatus 


class MPMHE:

    name = "MP-MHE"
    name_long = "Moving-Horizon Filter with 3rd order mass point model, and position measurements"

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

    # The input vector is:
    # j (jerk vector)
    nu = 3
    input_desc = (
            "j_x", "j_y", "j_z",
            )

    # integral reference vector dimension
    ny = nz + nu
    # terminal reference vector dimension
    ny_e = nz

    pickleable = False
    has_acceleration = True

    horizon_length = 25


    @dataclass
    class Parameters:
        w_z: float
        w_u: float
        w_e: float
        c_f: float

        lb = 1e-4 * np.ones((4,))
        ub = np.array((1e4, 1e4, 1e4, 1.0)) # the max. reasonable value for the forgetting coefficient c_f is 1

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
            return None


    def __init__(self, default_dt = 0.04, params = None):
        self.solver = None
        self.model = MPMHE.acados_model()
        if params is not None:
            self.set_parameters(params)
        
        self.cur_horizon = 0
        # duration of horizon
        self.Tf = default_dt * self.horizon_length

# #{ def set_parameters(self, params):

    def set_parameters(self, params):
        self.params = params

        self.W = np.zeros((self.ny, self.ny))
        self.W[0:3, 0:3] = self.params.w_z * np.eye(3)
        self.W[3:6, 3:6] = self.params.w_u * np.eye(3)

        self.W_e = self.params.w_e * np.eye(self.ny_e)

        if self.solver is None:
            self.solver = MPMHE.acados_solver(self.model, self.horizon_length, self.Tf, self.W, self.W_e)

# #} end of def set_parameters(self, params):

    # #{ def acados_model() -> AcadosModel:
    
    @staticmethod
    def acados_model() -> AcadosModel:

        model_name = "mass_point_3rd_order_mhe"

        # state vector
        p_x = SX.sym('p_x')
        p_y = SX.sym('p_y')
        p_z = SX.sym('p_z')

        v_x = SX.sym('v_x')
        v_y = SX.sym('v_y')
        v_z = SX.sym('v_z')

        a_x = SX.sym('a_x')
        a_y = SX.sym('a_y')
        a_z = SX.sym('a_z')

        x = vertcat(
                    p_x,        p_y,        p_z, 
                    v_x,        v_y,        v_z, 
                    a_x,        a_y,        a_z, 
                    ) 

        # input vector
        j_x      = SX.sym('j_x')
        j_y      = SX.sym('j_y')
        j_z      = SX.sym('j_z')

        u = vertcat(j_x, j_y, j_z)

        # state derivative
        p_x_dot = SX.sym('p_x_dot')
        p_y_dot = SX.sym('p_y_dot')
        p_z_dot = SX.sym('p_z_dot')

        v_x_dot = SX.sym('v_x_dot')
        v_y_dot = SX.sym('v_y_dot')
        v_z_dot = SX.sym('v_z_dot')

        a_x_dot = SX.sym('a_x_dot')
        a_y_dot = SX.sym('a_y_dot')
        a_z_dot = SX.sym('a_z_dot')

        # dynamics
        xdot = vertcat(p_x_dot,         p_y_dot,        p_z_dot, 
                       v_x_dot,         v_y_dot,        v_z_dot, 
                       a_x_dot,         a_y_dot,        a_z_dot, 
                       )

        # algebraic variables
        z = []

        # parameters
        p = []

        f_expl = vertcat(v_x,           v_y,            v_z,
                         a_x,           a_y,            a_z,
                         j_x,           j_y,            j_z,
                         )

        # add the input
        f_expl[6:9] += u
        f_impl = xdot - f_expl

        model = AcadosModel()

        model.f_impl_expr = f_impl
        model.f_expl_expr = f_expl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.z = z
        model.p = p
        model.name = model_name

        return model
    
    # #} end of def acados_model() -> AcadosModel:

    # #{ def acados_solver(model: AcadosModel, N: int, Tf, Q, Q0, R) -> AcadosOcpSolver:
    
    @staticmethod
    def acados_solver(model: AcadosModel, N: int, tf, W, W_e) -> AcadosOcpSolver:

        ocp = AcadosOcp()

        ocp.model = model

        nx = MPMHE.nx # dimension of the state vector
        nu = MPMHE.nu # dimension of the input vector
        nz = MPMHE.nz # dimension of the measurement vector
        ny = MPMHE.ny # dimension of the integral reference vector
        ny_e = MPMHE.ny_e # dimension of the terminal reference vector

        ocp.solver_options.N_horizon = N

        ## set cost
        ocp.cost.cost_type_0 = 'LINEAR_LS' # 'LINEAR_LS'
        ocp.cost.W_0 = W

        ocp.cost.Vx_0 = np.zeros((ny, nx))
        ocp.cost.Vx_0[0:nz, 0:nz] = np.eye(nz)

        ocp.cost.Vu_0 = np.zeros((ny, nu))
        ocp.cost.Vu_0[nz:nz+nu, :] = np.eye(nu)

        ocp.cost.yref_0 = np.zeros((ny,))

        # intermediate
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.W = W
        ocp.cost.Vx = ocp.cost.Vx_0
        ocp.cost.Vu = ocp.cost.Vu_0
        ocp.cost.yref = np.zeros((ny,))

        # terminal
        ocp.cost.cost_type_e = 'LINEAR_LS'
        ocp.cost.W_e = W_e
        ocp.cost.Vx_e = np.zeros((ny_e, nx))
        ocp.cost.Vx_e[0:nz, 0:nz] = np.eye(nz)
        ocp.cost.yref_e = np.zeros((ny_e, ))

        # ocp.solver_options.qp_solver = 'FULL_CONDENSING_QPOASES'
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.cost_scaling = np.ones((N+1,)) # we do not want to scale with the time step

        # set prediction horizon
        ocp.solver_options.tf = tf

        ocp.solver_options.nlp_solver_type = 'SQP'
        # ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        ocp.solver_options.nlp_solver_max_iter = 200

        acados_solver = AcadosOcpSolver(ocp, json_file = "acados_ocp_mpmhe.json", verbose=False)

        return acados_solver
    
    # #} end of def acados_solver(model: AcadosModel, N: int, h, Q, Q0, R) -> AcadosOcpSolver:

    def update(self, measurements):
        N = len(measurements)
        # special case - at least two samples are required for the solver to work
        if N == 1:
            x = np.zeros((self.nx,))
            x[:3] = measurements[0][0].flatten()
            self.cur_horizon = N
            return np.array(x)

        if N != self.cur_horizon:
            tsteps = np.zeros((N-1, ))
            for it in range(0, N-1):
                tsteps[it] = measurements[it+1][1]
            self.solver.set_new_time_steps(tsteps)

            k_W = (1.0 - self.params.c_f) / (N - 1)
            yref = np.zeros((self.ny, ))
            for it in range(0, N-1):
                yref[:self.nz] = measurements[it][0].flatten()
                c_W = k_W * it + self.params.c_f
                W_it = c_W * self.W
                self.solver.cost_set(it, "yref", yref)
                self.solver.cost_set(it, "W", W_it)
            # the last measurement has as different form (no input)
            it = N-1
            yref_e = measurements[it][0].flatten()
            self.solver.cost_set(it, "yref", yref_e)
            self.solver.cost_set(it, "W", self.W_e)

            self.cur_horizon = N
        # this speeds up computation after the measurement buffer fills up
        # by avoiding some operations related to changing the time steps and weights
        else:
            yref = np.zeros((self.ny, ))
            for it in range(0, N-1):
                yref[:self.nz] = measurements[it][0].flatten()
                self.solver.cost_set(it, "yref", yref)
            # the last measurement has as different form (no input)
            it = N-1
            yref_e = measurements[it][0].flatten()
            self.solver.cost_set(it, "yref", yref_e)

        # solve MHE problem
        status = self.solver.solve()
        status = AcadosStatus(status)

        if status != AcadosStatus.SUCCESS and status != AcadosStatus.MAXITER:
            raise Exception(f'acados returned status {status}.')
        if status == AcadosStatus.MAXITER:
            print("Warning: MAXITER reached when solving the MHE.")

        x = self.solver.get(N-1, "x")
        return np.array(x)

    def reset(self):
        self.cur_horizon = 0
        self.solver.reset()
