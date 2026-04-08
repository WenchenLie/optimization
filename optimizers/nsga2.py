import random
import json
from pathlib import Path
from typing import Callable, Literal
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pyplot import Figure
from mpl_toolkits.mplot3d import Axes3D
from .base_optimizer import BaseOptimizer

"""
NSGA-II 多目标优化算法
支持向量化目标函数批量求值
"""

class Individual:
    def __init__(self):
        self.solution: list[float] = []  # 基因 (变量值 x, y, ...)
        self.objectives: list[float] = []  # 目标函数值 [f1, f2, ...]
        self.cv: float = 0.0  # 违反约束程度 (Constraint Violation), 0表示可行
        self.rank = 0  # 非支配排序等级 (Rank 0 是最好的)
        self.crowding_dist = 0  # 拥挤度距离 (越大越好)
        self.domination_count = 0 
        self.dominated_solutions: list[Individual] = []

    def __repr__(self):
        status = "Feasible" if self.cv <= 1e-9 else f"Violated({self.cv:.2f})"
        return f"[{status}] Rank: {self.rank} Dist: {self.crowding_dist:.2f} Obj: {self.objectives}"


class NSGA2(BaseOptimizer):
    def __init__(self, 
        pop_size: int,
        max_gen: int, 
        obj_func: Callable,
        num_obj: int,
        bounds: np.ndarray,
        seed: int,
        xo_rate: float, 
        m_rate: float, 
        eta_c: float, 
        eta_m: float,
        cons_funcs: Callable = None,
        obj_names: list[str] = None,
        random_seed: int = None
    ):
        super().__init__(pop_size, max_gen, obj_func, num_obj, bounds, seed)
        self.xo_rate = xo_rate
        self.m_rate = m_rate
        self.eta_c = eta_c
        self.eta_m = eta_m
        self.cons_funcs = cons_funcs
        self.num_vars = len(bounds)  # 维度(输入变量个数)
        self.population: list[Individual] = []
        if obj_names is None:
            self.obj_names = [f'Obj-{i}' for i in range(1, num_obj + 1)]
        else:
            self.obj_names = obj_names
        self.random_seed = random_seed
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        self.x_init = None  # 初始位置
        self.y_init = None  # 初始目标值
        self.fig = None

    def evaluate_objectives(self, population: list[Individual]):
        """批量计算目标函数"""
        if not population:
            return
        
        # 将整个种群或子代的 decision variables 组合成 (N, dim) 的 ndarray
        X = np.array([ind.solution for ind in population])
        
        # 调用目标函数进行批量求值，返回 (N, n_obj) 的 ndarray
        Y = self.obj_func(X)
        
        # 将求得的结果赋回给每一个 Individual
        for i, ind in enumerate(population):
            ind.objectives = Y[i].tolist()

    def calculate_constraints(self, ind: Individual):
        """计算约束违反程度 (CV)"""
        # 如果没有定义约束函数，默认所有解都是可行的
        if self.cons_funcs is None:
            ind.cv = 0.0
            return

        input_vars = ind.solution
        
        # 调用外部传入的约束函数
        cons_values = self.cons_funcs(*input_vars)
        
        # 统一处理为列表
        if not isinstance(cons_values, (list, tuple, np.ndarray)):
            cons_values = [cons_values]
            
        violation = 0.0
        for val in cons_values:
            if val > 0:
                violation += val
        
        ind.cv = violation

    # -----------------------------
    # 辅助方法
    # -----------------------------
    def dominates(self, ind1: Individual, ind2: Individual) -> bool:
        """判断 ind1 是否支配 ind2 (基于 Deb 的约束支配法则)"""
        if ind1.cv <= 1e-9 and ind2.cv > 1e-9:
            return True
        if ind1.cv > 1e-9 and ind2.cv <= 1e-9:
            return False
        if ind1.cv > 1e-9 and ind2.cv > 1e-9:
            return ind1.cv < ind2.cv

        and_condition = True
        or_condition = False
        for i in range(len(ind1.objectives)):
            if ind1.objectives[i] > ind2.objectives[i]:
                and_condition = False
            if ind1.objectives[i] < ind2.objectives[i]:
                or_condition = True
        return and_condition and or_condition

    # -----------------------------
    # 核心算法组件
    # -----------------------------
    def fast_non_dominated_sort(self, population: list[Individual]) -> list[list[Individual]]:
        """快速非支配排序算法"""
        fronts: list[list[Individual]] = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
            
            for q in population:
                if self.dominates(p, q):
                    p.dominated_solutions.append(q)
                elif self.dominates(q, p):
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 0
                fronts[0].append(p)
                
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 1
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
            
        fronts.pop()
        return fronts

    def calculate_crowding_distance(self, front: list[Individual]):
        l = len(front)
        if l == 0:
            return
        
        for ind in front:
            ind.crowding_dist = 0
            
        num_objs = len(front[0].objectives)
        
        for m in range(num_objs):
            front.sort(key=lambda x: x.objectives[m])
            
            front[0].crowding_dist = float('inf')
            front[l-1].crowding_dist = float('inf')
            
            m_min = front[0].objectives[m]
            m_max = front[l-1].objectives[m]
            
            if m_max == m_min:
                continue
                
            for i in range(1, l-1):
                if front[i].crowding_dist != float('inf'):
                    dist = (front[i+1].objectives[m] - front[i-1].objectives[m]) / (m_max - m_min)
                    front[i].crowding_dist += dist

    def selection_tournament(self, population: list[Individual]) -> Individual:
        """锦标赛选择"""
        p1 = random.choice(population)
        p2 = random.choice(population)
        
        if p1.rank < p2.rank:
            return p1
        elif p1.rank > p2.rank:
            return p2
        else:
            if p1.crowding_dist > p2.crowding_dist:
                return p1
            else:
                return p2

    def crossover(self, p1: Individual, p2: Individual) -> tuple[Individual, Individual]:
        """模拟二进制交叉 (SBX)"""
        off1 = Individual()
        off2 = Individual()
        off1.solution = p1.solution[:]
        off2.solution = p2.solution[:]
        
        if random.random() <= self.xo_rate:
            for i in range(self.num_vars):
                if random.random() <= 0.5:
                    if abs(p1.solution[i] - p2.solution[i]) > 1e-14:
                        y1 = min(p1.solution[i], p2.solution[i])
                        y2 = max(p1.solution[i], p2.solution[i])
                        
                        lb, ub = self.bounds[i]
                        
                        rand = random.random()
                        beta = 1.0 + (2.0 * (y1 - lb) / (y2 - y1))
                        alpha = 2.0 - beta**-(self.eta_c + 1.0)
                        if rand <= (1.0 / alpha):
                            beta_q = (rand * alpha)**(1.0 / (self.eta_c + 1.0))
                        else:
                            beta_q = (1.0 / (2.0 - rand * alpha))**(1.0 / (self.eta_c + 1.0))
                            
                        c1 = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))
                        c2 = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))
                        
                        c1 = min(max(c1, lb), ub)
                        c2 = min(max(c2, lb), ub)
                        
                        off1.solution[i] = c1
                        off2.solution[i] = c2
        return off1, off2

    def mutation(self, ind: Individual):
        """多项式变异"""
        for i in range(self.num_vars):
            if random.random() <= self.m_rate:
                y = ind.solution[i]
                lb, ub = self.bounds[i]
                delta_1 = (y - lb) / (ub - lb)
                delta_2 = (ub - y) / (ub - lb)
                
                rand = random.random()
                mut_pow = 1.0 / (self.eta_m + 1.0)
                
                if rand <= 0.5:
                    xy = 1.0 - delta_1
                    val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy**(self.eta_m + 1.0))
                    delta_q = val**mut_pow - 1.0
                else:
                    xy = 1.0 - delta_2
                    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy**(self.eta_m + 1.0))
                    delta_q = 1.0 - val**mut_pow
                    
                y = y + delta_q * (ub - lb)
                y = min(max(y, lb), ub)
                ind.solution[i] = y

    # -----------------------------
    # 主运行逻辑
    # -----------------------------
    def optimize(self):
        # 1. 初始化种群
        print(f"Initializing population with size {self.pop_size}...")
        self.population = []
        self.x_init = []
        self.y_init = []
        
        # 预先生成初始解
        for _ in range(self.pop_size):
            ind = Individual()
            ind.solution = [random.uniform(r[0], r[1]) for r in self.bounds]
            self.population.append(ind)
            
        # 批量计算初始种群的目标函数
        self.evaluate_objectives(self.population)
        
        # 计算约束并记录初始数据
        for ind in self.population:
            self.calculate_constraints(ind)
            self.x_init.append(ind.solution)
            self.y_init.append(ind.objectives)
            
        self.x_init = np.array(self.x_init)
        self.y_init = np.array(self.y_init)
        
        self.fast_non_dominated_sort(self.population)
        
        # 2. 迭代循环
        for gen in range(self.max_gen):
            if (gen + 1) % 10 == 0:
                print(f"NSGA-II: Generation {gen+1}/{self.max_gen}")
            
            # 2.1 选择、交叉、变异产生子代
            offspring_pop = []
            while len(offspring_pop) < self.pop_size:
                p1 = self.selection_tournament(self.population)
                p2 = self.selection_tournament(self.population)
                child1, child2 = self.crossover(p1, p2)
                self.mutation(child1)
                self.mutation(child2)
                offspring_pop.extend([child1, child2])
                
            # 批量计算子代的目标函数
            self.evaluate_objectives(offspring_pop)
            
            # 评估约束
            for child in offspring_pop:
                self.calculate_constraints(child)
                
            # 2.2 精英保留 (合并 -> 排序 -> 截断)
            combined_pop = self.population + offspring_pop
            fronts = self.fast_non_dominated_sort(combined_pop)
            
            new_population = []
            front_idx = 0
            
            while front_idx < len(fronts) and len(new_population) + len(fronts[front_idx]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[front_idx])
                new_population.extend(fronts[front_idx])
                front_idx += 1
                
            if len(new_population) < self.pop_size:
                last_front = fronts[front_idx]
                self.calculate_crowding_distance(last_front)
                last_front.sort(key=lambda x: x.crowding_dist, reverse=True)
                
                fill_count = self.pop_size - len(new_population)
                new_population.extend(last_front[:fill_count])
                
            self.population = new_population
        else:
            self.pareto_front = [ind for ind in self.population if ind.rank == 0]
            self.x_last = np.array([ind.solution for ind in self.pareto_front])
            self.y_last = np.array([ind.objectives for ind in self.pareto_front])

        print("Optimization Completed.")

    def plot_results(self):
        feasible_pop = [ind for ind in self.population if ind.cv <= 1e-9]
        if not feasible_pop:
            print("Warning: No feasible solutions found!")
            return

        if self.num_obj not in [2, 3]:
            print('仅支持2或3个目标函数的可视化')
            return

        if self.num_obj == 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(self.y_last[:, 0], self.y_last[:, 1], c='red', label='Pareto Optimal Solutions')
            ax.set_xlabel(self.obj_names[0])
            ax.set_ylabel(self.obj_names[1])
            ax.set_title('NSGA-II Optimization Results')
        elif self.num_obj == 3:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(self.y_last[:, 0], self.y_last[:, 1], self.y_last[:, 2], c='red', label='Pareto Optimal Solutions')
            ax.set_xlabel(self.obj_names[0])
            ax.set_ylabel(self.obj_names[1])
            ax.set_zlabel(self.obj_names[2])
        self.fig = fig
        plt.grid(True)
        plt.legend()
        plt.show()
    
    def plot_objs(self, n_samples: int):
        """随机生成n_samples个样本，并绘制目标函数值"""
        if self.num_obj not in [2, 3]:
            print('仅支持2或3个目标函数的可视化')
            return
            
        samples = [Individual() for _ in range(n_samples)]
        for ind in samples:
            ind.solution = [random.uniform(r[0], r[1]) for r in self.bounds]
            
        # 批量评估样本
        self.evaluate_objectives(samples)

        results = [[ind.objectives[i] for ind in samples] for i in range(self.num_obj)]
        if self.num_obj == 2:
            plt.figure(figsize=(8, 6))
            plt.scatter(results[0], results[1], c='blue', label='Sample Solutions')
            plt.xlabel('Objective 1')
            plt.ylabel('Objective 2')
            plt.title('Sample Optimization Results')
        elif self.num_obj == 3:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(results[0], results[1], results[2], c='blue', label='Sample Solutions')
            ax.set_xlabel('Objective 1')
            ax.set_ylabel('Objective 2')
            ax.set_zlabel('Objective 3')
            ax.set_title('Sample Optimization Results')
        plt.grid(True)
        plt.legend()
        plt.show()
    
    def output(self, folder: Path):
        if not folder.exists():
            folder.mkdir(parents=True)
        np.savetxt(folder / f'x_init.txt', self.x_init)
        np.savetxt(folder / f'y_init.txt', self.y_init)
        np.savetxt(folder / f'x_last.txt', self.x_last)
        np.savetxt(folder / f'y_last.txt', self.y_last)
        self.obj_names.append(self.random_seed)
        json.dump(self.obj_names, open(folder / f'obj_names.json', 'w'), indent=4)