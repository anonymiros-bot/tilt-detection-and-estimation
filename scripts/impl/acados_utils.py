from enum import Enum

class AcadosStatus(Enum):
    SUCCESS = 0
    NAN_DETECTED = 1
    MAXITER = 2
    MINSTEP = 3
    QP_FAILURE = 4
    READY = 5
    UNBOUNDED = 6
    TIMEOUT = 7
    # see https://docs.acados.org/python_interface/index.html#acados_template.acados_ocp_solver.AcadosOcpSolver.get_status
    # 0: Success (ACADOS_SUCCESS)
    # 1: NaN detected (ACADOS_NAN_DETECTED)
    # 2: Maximum number of iterations reached (ACADOS_MAXITER)
    # 3: Minimum step size reached (ACADOS_MINSTEP)
    # 4: QP solver failed (ACADOS_QP_FAILURE)
    # 5: Solver created (ACADOS_READY)
    # 6: Problem unbounded (ACADOS_UNBOUNDED)
    # 7: Solver timeout (ACADOS_TIMEOUT)

