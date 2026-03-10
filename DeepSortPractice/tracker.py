import numpy as np
import torch
from torchvision.ops import box_iou
from kalman_filter import KalmanFilter
from min_cost_matching import min_cost_matching
from track import Track

def _iou_cost(tracks, detections, track_indices, detection_indices):
    if len(track_indices) == 0 or len(detection_indices) == 0:
        return np.zeros((len(track_indices), len(detection_indices)))

    track_boxes = []
    for track_idx in track_indices:
        ltwh = tracks[track_idx].to_ltwh
        x1, y1, w, h = ltwh
        x2, y2 = x1 + w, y1 + h
        track_boxes.append([x1, y1, x2, y2])

    det_boxes = []
    for det_idx in detection_indices:
        ltwh = detections[det_idx].ltwh
        x1, y1, w, h = ltwh
        x2, y2 = x1 + w, y1 + h
        det_boxes.append([x1, y1, x2, y2])

    tensor_tracks = torch.tensor(track_boxes, dtype=torch.float32)
    tensor_dets = torch.tensor(det_boxes, dtype=torch.float32)

    iou_matrix_tensor = box_iou(tensor_tracks,tensor_dets)

    iou_matrix = iou_matrix_tensor.numpy()
    cost_matrix = 1.0 - iou_matrix
    return cost_matrix

class Tracker:
    def __init__(self, max_cosine_distance=0.2, max_age=30, n_init=3):
        self.max_cosine_distance = max_cosine_distance  # 外观特征匹配的阈值 (1 - cosine_similarity)
        self.max_age = max_age  # 轨迹最大存活帧数
        self.n_init = n_init  # 确认轨迹所需的连续命中次数

        self.kf = KalmanFilter()
        self.tracks = []  # 当前活动轨迹列表
        self._next_id = 1  # 下一个分配的轨迹 ID

    # ... (predict 和 update 方法保持与你提供的代码完全一致，不重复占用篇幅) ...
    # def predict(self): ...
    # def update(self, detections): ...
    # def _initiate_track(self, detection): ...

    def predict(self):
        """推进所有轨迹的状态到当前帧。"""
        for track in self.tracks:
            track.predict(self.kf)

    def update(self,detections):
        # 1. 划分阵营：区分“已确认(Confirmed)”和“未确认(Unconfirmed)”的轨迹
        # 已确认的轨迹：已经稳定跟踪了好几帧的老目标，值得用复杂的级联匹配去精细比对。
        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()
        ]
        # 未确认的轨迹：刚刚初始化、还在“试探期”的新目标，特征库还不稳定，直接扔去算 IoU 即可。
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()
        ]

        # ---------------- 阶段 A: 级联匹配 (Cascade Matching) ----------------
        # 将已确认的稳定轨迹与所有的检测框进行匹配。
        # 依赖于外观特征的余弦距离和马氏距离门控。
        matches_a, unmatched_tracks_a, unmatched_detections = self._match_cascade(
            confirmed_tracks, detections
        )

        # ---------------- 阶段 B: IoU 匹配 (IoU Matching) ----------------
        # 挑选出进入第二轮 IoU 匹配的“复活赛”候选人。
        # 候选人包括两类：
        # 1. 之前处于未确认状态的轨迹 (unconfirmed_tracks)。
        # 2. 在级联匹配中落选，但“仅仅在上一帧刚刚丢失”的轨迹。
        #    (注意：如果 time_since_update > 1，说明它丢失很久了，卡尔曼预测的框已经很不准了，
        #     此时用 IoU 去做空间匹配是非常危险的，容易发生 ID Switch，所以直接放弃空间匹配)。
        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update == 1
        ]

        # 将上一轮剩下的检测框 (unmatched_detections) 和候选轨迹进行 IoU 匹配。
        matches_b, unmatched_tracks_b, unmatched_detections = self._match_iou(
            iou_track_candidates, unmatched_detections, detections
        )

        # ---------------- 阶段 C: 合并与状态机结算 ----------------

        # 1. 合并两轮匹配成功的对 (matches_a 和 matches_b)
        matches = matches_a + matches_b

        # 2. 统计彻底宣告匹配失败的轨迹
        # 注意：unmatched_tracks_a 里那些 time_since_update > 1 的轨迹根本没参加 IoU 匹配，
        # 所以最终未匹配的轨迹 = 第一轮没配上的(且没参加第二轮或第二轮也失败的) + 第二轮没配上的。
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))

        # 3. 为匹配成功的轨迹“发工资” (状态更新)
        for track_idx, det_idx in matches:
            # 传入卡尔曼滤波器和真实的检测框，纠正轨迹的位置，并将新特征加入外观库。
            # 内部会将 time_since_update 清零，hits 增加。
            self.tracks[track_idx].update(self.kf, detections[det_idx])

        # 4. 对未匹配的轨迹记“旷工” (状态降级/删除)
        for track_idx in unmatched_tracks:
            # mark_missed 会判断：如果旷工太久(> max_age)或者还在试探期就旷工，
            # 就会把轨迹状态改为 Deleted。
            self.tracks[track_idx].mark_missed()

        # 5. 对多出来的、没人认领的检测框“招新” (创建新轨迹)
        for det_idx in unmatched_detections:
            self._initiate_track(detections[det_idx])

        # 6. 清理门户：将所有状态被标记为 Deleted 的轨迹从内存列表中彻底抹除。
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

    def _initiate_track(self, detection):
        """
        初始化新轨迹 (Initiation)
        当画面中出现一个全新的、无法与任何现有轨迹关联的检测框时调用。
        """
        # 利用卡尔曼滤波器的 initiate 方法，从 [中心x, 中心y, 宽高比, 高度]
        # 生成初始的 8 维状态均值 (mean) 和 8x8 维协方差矩阵 (covariance)。
        mean, covariance = self.kf.initiate(detection.to_xyah())

        # 创建新的 Track 对象，并赋予它一个全局唯一的 ID (self._next_id)。
        # 将这个检测框附带的 ReID 特征作为它的第一张“证件照”。
        self.tracks.append(
            Track(
                mean=mean,
                covariance=covariance,
                track_id=self._next_id,
                n_init=self.n_init,
                max_age=self.max_age,
                feature=detection.feature
            )
        )

        # 全局 ID 计数器自增，保证下一个新目标的 ID 绝不重复。
        self._next_id += 1



    #级联匹配
    def _match_cascade(self, track_indices, detections):
        """
        正统 DeepSORT 的灵魂：级联匹配 (Cascade Matching)。
        为什么要级联？因为我们要优先把检测框分配给“刚刚还在”的轨迹（age=1）。
        如果一个轨迹已经丢失了 10 帧 (age=10)，它的卡尔曼预测误差已经很大了，优先级应该排在后面。
        """
        matches = []
        unmatched_tracks = list(track_indices)
        unmatched_detections = list(range(len(detections)))

        # 按丢失的时间长短 (time_since_update) 逐级进行匹配
        # level 从 1 一直循环到 max_age
        for level in range(1, self.max_age + 1):
            # 如果所有的检测框都被抢光了，提前结束
            if not unmatched_detections:
                break

            # 挑出当前丢失时间恰好为 level 的轨迹
            level_track_indices = [
                k for k in unmatched_tracks
                if self.tracks[k].time_since_update == level
            ]

            # 如果当前层级没有轨迹，跳过进入下一级
            if not level_track_indices:
                continue

            # 使用通用匹配引擎，结合我们定义的外观+运动联合代价函数进行匹配
            level_matches, level_unmatched_tracks, unmatched_detections = min_cost_matching(
                self._appearance_and_mahalanobis_cost,  # 核心代价回调函数
                self.max_cosine_distance,  # 最大允许的外观特征距离
                self.tracks,
                detections,
                level_track_indices,
                unmatched_detections
            )

            matches.extend(level_matches)
            # 从未匹配的轨迹列表中剔除刚刚匹配成功的
            unmatched_tracks = list(set(unmatched_tracks) - set(k for k, _ in level_matches))

        return matches, unmatched_tracks, unmatched_detections

    #iou匹配(第二阶段匹配)
    def _match_iou(self, track_indices, detection_indices, detections):
        """
        第二阶段：IoU 匹配。用于拯救级联匹配中因为外观特征模糊而没匹配上的目标。
        通常我们将 max_iou_distance 设为 0.7 (即 IoU 必须大于 0.3 才能匹配)。
        """
        return min_cost_matching(
            self._iou_cost,  # 调用基于 PyTorch 的 IoU 代价函数 (上一次对话中写的)
            0.7,  # 最大允许的 IoU 距离 (1 - 0.3)
            self.tracks,
            detections,
            track_indices,
            detection_indices
        )

    def _iou_cost(self,tracks, detections, track_indices, detection_indices):
        if len(track_indices) == 0 or len(detection_indices) == 0:
            return np.zeros((len(track_indices), len(detection_indices)))

        track_boxes = []
        for track_idx in track_indices:
            ltwh = tracks[track_idx].to_ltwh()
            x1, y1, w, h = ltwh
            x2, y2 = x1 + w, y1 + h
            track_boxes.append([x1, y1, x2, y2])

        det_boxes = []
        for det_idx in detection_indices:
            ltwh = detections[det_idx].ltwh
            x1, y1, w, h = ltwh
            x2, y2 = x1 + w, y1 + h
            det_boxes.append([x1, y1, x2, y2])

        tensor_tracks = torch.tensor(track_boxes, dtype=torch.float32)
        tensor_dets = torch.tensor(det_boxes, dtype=torch.float32)

        iou_matrix_tensor = box_iou(tensor_tracks, tensor_dets)

        iou_matrix = iou_matrix_tensor.numpy()
        cost_matrix = 1.0 - iou_matrix
        return cost_matrix

    def _appearance_and_mahalanobis_cost(self, tracks, detections, track_indices, detection_indices):
        """
        计算级联匹配的代价矩阵。
        正统 DeepSORT 在这里融合了：
        1. 外观特征的余弦距离 (Cosine Distance) 作为主要代价。
        2. 卡尔曼滤波的马氏距离 (Mahalanobis Distance) 作为门控 (Gating) 否决权。
        """
        cost_matrix = np.zeros((len(track_indices), len(detection_indices)))
        det_features = np.array([detections[i].feature for i in detection_indices])
        # 获取所有检测框的观测坐标 [N, 4]
        measurements = np.array([detections[i].to_xyah() for i in detection_indices])

        for row, track_idx in enumerate(track_indices):
            track = tracks[track_idx]
            # 1. 计算外观特征余弦距离
            track_features = np.array(track.features)
            distances = 1.0 - np.dot(track_features, det_features.T)
            cost_matrix[row, :] = distances.min(axis=0)

            gating_dist = self.kf.gating_distance(
                track.mean, track.covariance, measurements
            )
            # 3. 门控否决 (Gating)
            # CHI2INV_95_FOR_4DF = 9.4877
            cost_matrix[row, gating_dist > 9.4877] = np.inf

        return cost_matrix