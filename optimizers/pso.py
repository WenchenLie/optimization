from typing import Callable
import numpy as np
from .base_optimizer import BaseOptimizer


class PSO(BaseOptimizer):
    def __init__(
        self,
        pop_size: int,
        max_gen: int, 
        obj_func: Callable,
        bounds: np.ndarray,
        seed: int = None,
        c1: float = 1.49445,
        c2: float = 1.49445,
        w_max: float = 0.9,
        w_min: float = 0.4
    ):
        """粒子群优化算法

        Args:
            pop_size (int): 粒子数量
            max_gen (int): 最大迭代次数
            obj_func (Callable): 目标函数
            bounds (np.ndarray): 位置边界(m, 2)
            seed (int): 随机种子
            c1 (float, optional): 个体认知因子
            c2 (float, optional): 社会经验因子
            w_max (float, optional): 最大权重系数
            w_min (float, optional): 最小权重系数
        """
        super().__init__(pop_size, max_gen, obj_func, 1, bounds, seed)
        self.c1 = c1
        self.c2 = c2
        self.w_max = w_max
        self.w_min = w_min

    def optimize(self):
        lower_bound = self.bounds[:, 0]
        upper_bound = self.bounds[:, 1]
        v_max = (upper_bound - lower_bound) * 0.2
        x = np.random.uniform(lower_bound, upper_bound, (self.pop_size, self.dim))
        v = np.random.uniform(0, 1, (self.pop_size, self.dim)) * 2 * v_max - v_max
        y = self.obj_func(x)
        pbest_x = x.copy()
        pbest_y = y.copy()
        best_idx = np.argmin(pbest_y)
        gbest_x = pbest_x[best_idx].copy()
        gbest_y = pbest_y[best_idx]
        history = [gbest_y]
        for gen in range(self.max_gen):
            w = self.w_max - (self.w_max - self.w_min) * (gen / self.max_gen)
            r1 = np.random.rand(self.pop_size, self.dim)
            r2 = np.random.rand(self.pop_size, self.dim)
            v = (w * v + self.c1 * r1 * (pbest_x - x) + self.c2 * r2 * (gbest_x - x))
            v = np.clip(v, -v_max, v_max)
            x = x + v
            x = np.clip(x, lower_bound, upper_bound)
            y = self.obj_func(x)
            improved_mask = y < pbest_y
            pbest_y[improved_mask] = y[improved_mask]
            pbest_x[improved_mask] = x[improved_mask]
            current_best_idx = np.argmin(pbest_y)
            if pbest_y[current_best_idx] < gbest_y:
                gbest_y = pbest_y[current_best_idx]
                gbest_x = pbest_x[current_best_idx].copy()
            history.append(gbest_y)
            
        return gbest_x, gbest_y, history

