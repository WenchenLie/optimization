import numpy as np
from optimizers import MOPSO, NSGA2, PSO


def obj_func1(x: np.ndarray):
    """
    Input shape: (pop_size, dim)
    Output shape: (pop_size, n_obj)
    """
    x = x.reshape(-1, 2)  # (pop_size, dim)
    x1, x2 = x[:, 0], x[:, 1]
    M = 3
    k = 10
    n = M + k - 1
    g = 0
    f1 = -(1 + g) * np.cos(np.pi/2*x1) * np.cos(np.pi/2*x2)
    f2 = -(1 + g) * np.cos(np.pi/2*x1) * np.sin(np.pi/2*x2)
    f3 = -(1 + g) * np.sin(np.pi/2*x1)
    result = np.vstack((f1, f2, f3)).T  # (pop_size, n_obj)
    return result

bounds1 = np.array([
    [0, 1],
    [0, 1]
])

def obj_func2(x: np.ndarray):
    """
    Input shape: (pop_size, dim)
    Output shape: (pop_size)
    """
    x = x.reshape(-1, 2)  # (pop_size, dim)
    x1, x2 = x[:, 0], x[:, 1]
    y = x1 ** 2 + x2 ** 2
    return y

bounds2 = np.array([
    [-1, 1],
    [-1, 1]
])

def cons_funcs(x1, x2) -> float:
    """输出值为负表示违反约束，离0越远，约束越严格"""
    M = 3
    k = 10
    n = M + k - 1
    g = 0
    f1 = -(1 + g) * np.cos(np.pi/2*x1) * np.cos(np.pi/2*x2)
    # f1应大于-0.6
    violation = -(f1 + 0.6)
    return violation

def example_mopso():
    optimizer = MOPSO(
        pop_size=200,
        max_gen=100,
        obj_func=obj_func1,
        num_obj=3,
        bounds=bounds1,
        seed=42,
        archive_size=20,
    )
    optimizer.optimize()
    optimizer.visualize2d()

def example_nsga2():
    optimizer = NSGA2(
        pop_size=100,
        max_gen=100,
        obj_func=obj_func1,
        num_obj=3,
        bounds=bounds1,
        seed=42,
        xo_rate=0.9,
        m_rate=0.1,
        eta_c=20,
        eta_m=20,
        cons_funcs=cons_funcs,
    )
    # optimizer.plot_objs(5000)
    optimizer.optimize()
    optimizer.plot_results()

def example_pso():
    optimizer = PSO(
        pop_size=50, 
        max_gen=100, 
        obj_func=obj_func2, 
        bounds=bounds2
    )
    best_x, best_y, history = optimizer.optimize()
    print(f"找到的最优位置 (X): {best_x}")
    print(f"最优目标函数值 (Y): {best_y}")

if __name__ == "__main__":
    # example_mopso()
    # example_nsga2()
    example_pso()
