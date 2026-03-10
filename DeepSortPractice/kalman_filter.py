import numpy as np
import scipy.linalg


class KalmanFilter:
    """
    一个用于跟踪图像空间中边界框的卡尔曼滤波器。
    状态空间为 8 维：(x, y, a, h, vx, vy, va, vh)
    观测空间为 4 维：(x, y, a, h)

    卡尔曼滤波的核心思想是：结合“系统本身的物理预测”和“外部传感器的观测”，
    得到一个比两者都更准确的“最优估计”。
    """

    def __init__(self):
        ndim, dt = 4, 1.

        # 1. 状态转移矩阵 (F / _motion_mat): 8x8 矩阵
        # 描述了系统如何基于匀速运动模型，从上一帧(t-1)自然过渡到当前帧(t)。
        # x_t = x_{t-1} + v_{x} * dt
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # 2. 观测矩阵 (H / _update_mat): 4x8 矩阵
        # 用于将 8 维的内部状态 (包含速度) 映射到 4 维的观测空间 (只有位置和形状)。
        # 因为 YOLO 检测器只能告诉我们包围框在哪，不能直接告诉我们速度。
        self._update_mat = np.eye(ndim, 2 * ndim)

        # 3. 噪声权重 (超参数)
        # 控制我们对“预测”和“观测”的不确定性估计。
        # 权重乘以包围框的高度(h)，意味着物体越大，其绝对位置波动的容忍度越高。
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160

    def initiate(self, measurement):
        """
        当有一个新的检测框且没有现成轨迹认领时，用它来初始化一个新的内部状态。

        参数:
        measurement: ndarray, [x, y, a, h] 格式的 YOLO 观测值。

        返回:
        mean: 初始状态均值 [x, y, a, h, 0, 0, 0, 0] (8维)
        covariance: 初始状态协方差矩阵 (8x8)
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)  # 刚出现时，假设速度为 0
        mean = np.r_[mean_pos, mean_vel]  # 拼接为 8 维向量

        # 初始化协方差矩阵 (P): 初始时刻，我们对位置比较确定(因为有观测)，
        # 但对速度极其不确定(因为速度被强行设为0)，所以速度的初始方差给得很大(乘以10)。
        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3]
        ]
        covariance = np.diag(np.square(std))

        return mean, covariance

    def predict(self, mean, covariance):
        """
        预测步 (Prediction Step): "我猜物体下一帧在哪"
        利用物理惯性向前推演一帧。
        """
        # 过程噪声 (Q): 描述了匀速模型本身的不完美(比如物体其实偷偷加速了)。
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3]
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3]
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        # 均值预测: x_{t|t-1} = F * x_{t-1}
        mean = np.dot(self._motion_mat, mean)
        # 协方差预测 (不确定性增加): P_{t|t-1} = F * P_{t-1} * F^T + Q
        covariance = np.linalg.multi_dot((
            self._motion_mat, covariance, self._motion_mat.T)) + motion_cov

        return mean, covariance

    def project(self, mean, covariance):
        """
        投影步 (Projection):
        将 8 维的预测状态降维投影到 4 维的观测空间，并加上观测传感器(YOLO)的固有噪声。
        这是计算马氏距离和更新卡尔曼增益的通用前置步骤。
        """
        # 观测噪声 (R): YOLO 框本身的抖动误差
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3]
        ]
        innovation_cov = np.diag(np.square(std))

        # 映射均值: H * x
        projected_mean = np.dot(self._update_mat, mean)
        # 映射协方差并加上观测噪声: H * P * H^T + R
        projected_cov = np.linalg.multi_dot((
            self._update_mat, covariance, self._update_mat.T)) + innovation_cov

        return projected_mean, projected_cov

    def update(self, mean, covariance, measurement):
        """
        更新步 (Update Step): "根据 YOLO 的实际观测，纠正我的预测"
        综合预测值和观测值，计算后验估计。
        """
        # 1. 极其优雅地复用 project 方法拿到映射后的均值和协方差
        projected_mean, projected_cov = self.project(mean, covariance)

        # 2. 计算卡尔曼增益 (Kalman Gain, K)
        # K = P * H^T * (H * P * H^T + R)^-1
        # 我们使用 Cholesky 分解求解线性方程组，比直接计算矩阵的逆 (np.linalg.inv) 在数值上更稳定且更快速。
        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, self._update_mat.T).T, check_finite=False).T

        # 3. 计算创新向量 (Innovation / Residual)
        # 即 YOLO 实际观测值 与 卡尔曼预测值 之间的偏差
        innovation = measurement - projected_mean

        # 4. 计算后验均值和协方差 (最终状态)
        # x_new = x + K * innovation
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        # P_new = P - K * H * P
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, projected_cov, kalman_gain.T))

        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements, only_position=False):
        """
        计算状态分布与一系列实际观测值之间的马氏距离平方 (Mahalanobis distance)。
        用于 Tracker 中的级联匹配门控，剔除物理上不可能的匹配(如瞬间转移)。
        """
        # 1. 将预测分布映射到 4 维观测空间
        mean, covariance = self.project(mean, covariance)

        # 只有在非常特殊的情况下(通常不启用)才会只计算 [x, y] 距离
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]

        # 2. 对投影后的协方差矩阵进行 Cholesky 分解
        cholesky_factor = np.linalg.cholesky(covariance)

        # 3. 创新向量矩阵 d，形状为 [N, 4]，N 为检测框数量
        d = measurements - mean

        # 4. 解线性方程组计算距离
        # 求解 L * z = d^T，其中 L 是 Cholesky 因子，d^T 形状为 [4, N]
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False, overwrite_b=True)

        # 马氏距离的平方等于 z 的列向量的点积
        # 形状返回为 [N]，代表该轨迹与当前帧这 N 个检测框各自的马氏距离平方
        squared_maha = np.sum(z * z, axis=0)

        return squared_maha