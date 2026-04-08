from typing import Callable
import numpy as np
from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    def __init__(
        self,
        pop_size: int,
        max_gen: int, 
        obj_func: Callable,
        num_obj: int,
        bounds: np.ndarray,
        seed: int = None,
        *args,
        **kwargs
    ):
        self.pop_size = pop_size  # Number of individuals
        self.max_gen = max_gen  # Maximum number of generations
        self.obj_func = obj_func  # Objective functions with input shape (pop_size, dim) and output shape (pop_size, num_objes)
        self.num_obj = num_obj  # Number of objectives
        self.bounds = bounds  # Bounds of the search space with shape (dim, 2)
        self.seed = seed  # Random seed
        self.dim = len(bounds)  # Dimension of the search space
        self.args = args
        self.kwargs = kwargs
        if seed is not None:
            np.random.seed(seed)

    @abstractmethod
    def optimize(self):
        pass