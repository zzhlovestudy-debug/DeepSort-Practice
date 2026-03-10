#轨迹管理器
class TrackState:
    """定义轨迹生命周期的枚举类"""
    Tentative = 1  # 试探态：刚出现，需要连续多次匹配成功才能转为确认态
    Confirmed = 2  # 确认态：稳定跟踪的轨迹
    Deleted = 3  # 删除态：丢失太久，将被移除

class Track:
    """
    单个目标的轨迹对象，保存其运动状态、特征和生命周期。
    """
    def __init__(self, mean, covariance, track_id, n_init, max_age, feature=None):
        self.mean = mean #卡尔曼滤波状态均值(8维)
        self.covariance = covariance # 卡尔曼滤波状态协方差矩阵 (8x8)
        self.track_id = track_id #唯一的轨迹ID
        self.hits = 1 #成功匹配到检测框的次数
        self.age = 1 #自轨迹创建以来的总帧数
        self.time_since_update = 0 # 距离上一次成功匹配已经过去了多少帧

        self.state = TrackState.Tentative  # 初始状态为试探态
        self.features = []  # 保存目标的历史外观特征库（用于计算余弦距离）
        if feature is not None:
            self.features.append(feature)
        self._n_init = n_init  # 连续匹配多少次后转为 Confirmed
        self._max_age = max_age  # 最大允许丢失多少帧后转为 Deleted

    def to_ltwh(self):
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:]/2
        return ret

    def predict(self,kf):
        self.mean, self.covariance = kf.predict(self.mean,self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf, detection):
        """使用关联到的检测框更新轨迹状态"""
        self.mean, self.covariance = kf.update(self.mean, self.covariance, detection.to_xyah())
        self.features.append(detection.feature)
        self.hits += 1
        self.time_since_update = 0
        # 状态机升级：如果是试探态，且连续匹配次数达标，升级为确认态
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self):
        """当轨迹在当前帧没有匹配到检测框时调用"""
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_confirmed(self):
        return self.state == TrackState.Confirmed

    def is_deleted(self):
        return self.state == TrackState.Deleted
