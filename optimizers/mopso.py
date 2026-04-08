from typing import Callable
import numpy as np
from .base_optimizer import BaseOptimizer


class _Swarm:
    """种群类"""
    def __init__(self, pop_size: int, dim: int, bounds: np.ndarray):
        """初始化种群

        Args:
            m (int): 粒子数
            n (int): 维度
            bounds (np.ndarray): 位置边界(pop_size, dim)
        """
        self.pop_size = pop_size  # 粒子数
        self.bounds = bounds  # 边界(pop_size, dim)
        self.x: np.ndarray = np.zeros((pop_size, dim))  # 位置(pop_size, dim)
        for i in range(dim):
            self.x[:, i] = np.random.uniform(bounds[i, 0], bounds[i, 1], pop_size)  # 初始化随机位置
        self.v: np.ndarray = np.zeros((pop_size, dim))  # 初始化速度
        self.pbest = self.x.copy()  # 个体最优位置(pop_size, dim)
        self.gbest: np.ndarray | None = None  # 全局最优位置(pop_size, dim)


class MOPSO(BaseOptimizer):
    """多目标粒子群优化"""
    def __init__(
        self,
        pop_size: int,
        max_gen: int,
        obj_func: Callable,
        num_obj: int,
        bounds: np.ndarray,
        seed: int = None,
        archive_size: int = None,
        w1: float = 0.9,
        w2: float = 0.4,
        c1: float = 1.0,
        c2: float = 1.0,
    ):
        """多目标粒子群优化

        Args:
            pop_size (int): 粒子数量
            max_gen (int): 最大迭代次数
            obj_func (Callable): 目标函数
            num_obj (int): 目标数
            bounds (np.ndarray): 位置边界(m, 2)
            seed (int): 随机种子
            archive_size (int, optional): 存档数量
            w1 (float, optional): 初始惯性权重
            w2 (float, optional): 最终惯性权重
            c1 (float, optional): 学习因子
            c2 (float, optional): 学习因子
        
        Note:
        -----
        所有目标函数均应为最小化问题，即目标函数值越小越好
        """
        super().__init__(pop_size, max_gen, obj_func, num_obj, bounds, seed)
        self.archive_size = archive_size
        self.w1 = w1
        self.w2 = w2
        self.c1 = c1
        self.c2 = c2
        self.swarm = _Swarm(self.pop_size, self.dim, bounds)  # 初始化种群
        self.x = self.swarm.x  # 位置
        self.x_history = np.zeros((self.pop_size, self.dim, max_gen))  # 历史位置
        self.x_history[:, :, 0] = self.x
        self.v = self.swarm.v  # 速度
        self.x_init = self.x.copy()  # 初始处置
        self.y_init = self._get_y(self.x_init)  # 初始目标值(m, num_obj)
        self.archive: np.ndarray | None = None  # 外部存档(位置)(*, n)
        self.archive_history: list[np.ndarray] = []  # 外部存档(位置)
        self.archive_y: np.ndarray | None = None  # 外部存档历史(目标值)(*, num_obj)
        self.archive_y_history: list[np.ndarray] = []  # 外部存档历史(目标值)(*, num_obj, max_gen)
        self.y = self._get_y(self.x)  # 目标值(m, num_obj)
        self.y_history = np.zeros((self.pop_size, self.num_obj, max_gen))  # 历史目标值
        self.y_history[:, :, 0] = self.y
        self.pbest = self.x.copy()
        self.pbest_y = self.y.copy()

    def _get_y(self, x: np.ndarray) -> np.ndarray:
        """计算目标函数值
        Args:
            x (np.ndarray): 种群位置(m, n)

        Returns:
            np.ndarray: 目标函数值(m, num_obj)
        """
        # return np.vstack([f(x) for f in self.objectives]).T
        # return np.vstack([[self.obj_funcs(*input)[i] for i in range(self.num_obj)]]).T
        return self.obj_func(x)

    def _get_gbest(self) -> np.ndarray:
        """为每个粒子随机选择一个全局最优位置，采用轮盘赌规则，拥挤距离越大，被选择概率越大

        Returns:
            np.ndarray: 全局最优位置(m, n)
        """
        gbest = np.zeros((self.pop_size, self.dim))
        if self.archive is None or len(self.archive) == 0:
            # 若存档为空，随机生成gbest
            for i in range(self.dim):
                gbest[:, i] = np.random.uniform(self.bounds[i, 0],
                                                self.bounds[i, 1], self.pop_size)
        else:
            cd = self._crowding_distance(self.archive_y)

            cd_without_inf = cd[cd != np.inf]
            if len(cd_without_inf) > 0:
                cd_max = max(cd_without_inf)
            else:
                cd_max = 1

            fitness = np.zeros_like(cd)
            for i, d in enumerate(cd):
                if d == np.inf:
                    fitness[i] = 10 * cd_max
                else:
                    fitness[i] = d

            if np.sum(fitness) == 0:
                prob = np.ones(len(self.archive)) / len(self.archive)
            else:
                prob = fitness / np.sum(fitness)  # 轮盘赌概率
            selected_indices = np.random.choice(len(self.archive), size=self.pop_size,
                                                p=prob)
            gbest = self.archive[selected_indices]

        return gbest

    def _update_archive(self, gen: int):
        """更新外部存档"""
        # 将种群中非支配解添加至存档
        non_dominated = []
        for i in range(self.pop_size):
            is_dominated = False  # 当前粒子(x[i])是否被支配
            for j in range(self.pop_size):
                if i == j:
                    continue
                if self._dominate(self.y[j], self.y[i]):
                    is_dominated = True  # 当前种群中至少有一个解支配xi，不添加至存档
                    break
            if not is_dominated:
                non_dominated.append(self.x[i])
        if self.archive is None:
            self.archive = np.array(non_dominated)
        else:
            self.archive = np.vstack([self.archive, non_dominated])
        self.archive_y = self._get_y(self.archive)

        # 检查存档，移除被支配的解
        if len(self.archive) > 0:
            non_dominated_archive = []  # 存档中的非支配解
            for i in range(len(self.archive)):
                is_dominated = False  # 存档中当前解是否被支配
                for j in range(len(self.archive)):
                    if i == j:
                        continue
                    if self._dominate(self.archive_y[j], self.archive_y[i]):
                        is_dominated = True  # 存档中至少有一个解支配xi，不保留
                        break
                if not is_dominated:
                    non_dominated_archive.append(self.archive[i])
            self.archive = np.array(non_dominated_archive)
            self.archive_y = self._get_y(self.archive)

        # 修剪存档
        if self.archive_size is not None and len(self.archive) > self.archive_size:
            cd = self._crowding_distance(self.archive_y)  # 存档的拥挤距离
            idx = np.argsort(cd)[::-1]  # 按拥挤距离排序(从大到小)
            self.archive = self.archive[idx[:self.archive_size]]
            self.archive_y = self._get_y(self.archive)
        
        # 记录存档历史
        self.archive_y_history.append(self.archive_y.copy())

    def optimize(self) -> tuple[np.ndarray, np.ndarray]:
        """进行优化

        Returns:
            tuple[np.ndarray, np.ndarray]: Pareto前沿的位置，Pareto前沿的目标值
        """
        for gen in range(self.max_gen):
            w = self.w1 - (self.w1 - self.w2) * gen / self.max_gen  # 自适应惯性权重
            gbest = self._get_gbest()  # 全局最优位置(m, n)
            r1, r2 = np.random.rand(self.pop_size, self.dim), np.random.rand(self.pop_size, self.dim)
            pbest = self.swarm.pbest  # 个体最优位置(m, n)

            # 更新速度和位置
            self.v = w * self.v + \
                     self.c1 * r1 * (pbest - self.x) + \
                     self.c2 * r2 * (gbest - self.x)
            self.x += self.v
            self.x = np.clip(self.x, self.bounds[:, 0], self.bounds[:, 1])
            self.y = self._get_y(self.x)  # 目标值(m, num_obj)
            self.y_history[..., gen] = self.y

            # 更新个体最优位置pbest
            for i in range(self.pop_size):
                if self._dominate(self.y[i], self.pbest_y[i]):
                    self.pbest[i] = self.x[i]
                    self.pbest_y[i] = self.y[i]
                elif not self._dominate(self.pbest_y[i], self.y[i]) and np.random.rand() < 0.5:
                    # 如果互不支配，则以一定概率更新，保持多样性
                    self.pbest[i] = self.x[i].copy()
                    self.pbest_y[i] = self.y[i].copy()

            # 更新外部存档
            self._update_archive(gen)

            if (gen + 1) % 10 == 0 or gen + 1 == self.max_gen:
                print(f"Iter {gen + 1}/{self.max_gen}, Archive Size: {len(self.archive) if self.archive is not None else 0}")

        pareto_x = self.archive
        pareto_y = self.archive_y
        return pareto_x, pareto_y

    @staticmethod
    def _crowding_distance(y: np.ndarray) -> np.ndarray:
        """根据目标函数值计算拥挤距离

        Args:
            y (np.ndarray): 目标函数值(m, num_obj)

        Returns:
            np.ndarray: 拥挤距离(m,)
        """
        m, num_obj = y.shape
        if m <= 2:
            return np.full(m, np.inf)

        cd = np.zeros(m)  # 拥挤距离

        for i in range(num_obj):
            # 按第i个目标函数计算拥挤距离
            idx = np.argsort(y[:, i])  # 按目标函数值排序(从小到大)
            sorted_y = y[idx, i]
            y_range = sorted_y[-1] - sorted_y[0]
            if y_range < 1e-12:
                continue  # 目标函数值相同，不计算拥挤距离

            cd[idx[0]] = np.inf  # 边界点拥挤距离设为无穷大
            cd[idx[-1]] = np.inf

            for j in range(1, m - 1):
                # 计算中间点的拥挤距离
                cd[idx[j]] += (sorted_y[j + 1] - sorted_y[j - 1]) / y_range

        return cd

    def visualize2d(self):
        """可视化二维目标空间"""
        if self.num_obj != 2:
            print('只能可视化二维目标空间')
            return
        import matplotlib.pyplot as plt
        if self.archive is not None and len(self.archive) > 0:
            archive_y = self._get_y(self.archive)
            plt.scatter(archive_y[:, 0], archive_y[:, 1], c='blue', label='Pareto Front')
        plt.scatter(self.y[:, 0], self.y[:, 1], c='red', alpha=0.5, label='Particles')
        plt.xlabel('Objective 1')
        plt.ylabel('Objective 2')
        plt.title('MOPSO Optimization')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

    def plot_init_swarm2d(self, num: int):
        """生成二维初始种群位置图(仅限于二维问题)

        Args:
            num (int): 粒子数量
        """
        if self.num_obj != 2:
            print('只能可视化二维目标空间')
            return
        import matplotlib.pyplot as plt
        swarm = _Swarm(num, self.dim, self.bounds)  # 初始化种群(仅用于绘图)
        x = swarm.x
        y = self._get_y(x)
        plt.scatter(y[:, 0], y[:, 1], c='red', alpha=0.5, label='Particles')
        plt.xlabel('Objective 1')
        plt.ylabel('Objective 2')
        plt.title(f'Initial Swarm (m = {num})')
        plt.legend()
        plt.grid()
        plt.show()

    def export_history(self, output_dir: str):
        """导出目标函数值历史和Paroto前沿历史

        Args:
            output_dir (str): 输出目录
        """
        from pathlib import Path
        output_path = Path(output_dir)
        if not output_path.exists():
            output_path.mkdir(parents=True)
        np.save(output_path / 'y_history.npy', self.y_history)
        if not (output_path / 'archive_y_history').exists():
            import os
            os.mkdir(output_path / 'archive_y_history')
        for i in range(len(self.archive_y_history)):
            np.save(output_path / 'archive_y_history' / f'iter_{i+1}.npy', self.archive_y_history[i])
        print(f'历史数据已保存至 {output_path.resolve()}')
        print('文件包括:')
        print(f'  - y_history.npy: 目标函数值历史 ({self.pop_size}, {self.num_obj}, {self.max_gen})')
        print(f'  - archive_y_history.npy: Pareto前沿历史 ({self.pop_size}, {self.num_obj}, {self.max_gen})')

    @staticmethod
    def _dominate(y1: np.ndarray, y2: np.ndarray) -> bool:
        """判断y1是否支配y2

        Args:
            y1 (np.ndarray): 目标函数值1(num_obj,)
            y2 (np.ndarray): 目标函数值2(num_obj,)

        Returns:
            bool: 若y1支配y2，返回True，否则返回False

        Note:
        ----
        对于最小化问题，y1支配y2当且仅当:
        * 对于所有目标，y1 <= y2
        * 至少存在一个目标，y1 < y2
        """
        return np.all(y1 <= y2) and np.any(y1 < y2)

