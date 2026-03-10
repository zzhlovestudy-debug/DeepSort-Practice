import numpy as np
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou
import torch

# 卡方分布 0.95 置信度的阈值。
# 我们的观测空间是 4 维 (x, y, a, h)，对应的卡方分布阈值是 9.4877。
# 如果马氏距离大于这个值，说明在物理学上，物体不可能在一帧内瞬间移动到那个位置。
CHI2INV_95_FOR_4DF = 9.4877

def min_cost_matching(distance_metric_fn, max_distance, tracks, detections, track_indices, detection_indices):
    """
    通用匹配引擎：接收一个计算距离的函数，生成代价矩阵，并使用匈牙利算法求最优分配。

    参数:
    distance_metric_fn: 回调函数，用于计算代价矩阵 (如 iou_cost 或 feature_cost)
    max_distance: 距离阈值。大于这个代价的匹配将被强制拒绝。
    tracks, detections: 全局的轨迹和检测框列表
    track_indices, detection_indices: 参与本次匹配的索引

    返回:
    matches: 匹配成功的 (track_idx, detection_idx) 列表
    unmatched_tracks: 没匹配上的轨迹索引列表
    unmatched_detections: 没匹配上的检测框索引列表
    """

    # 1. 边缘情况：如果没有轨迹或检测框，直接返回全空
    if len(track_indices) == 0 or len(detection_indices) == 0:
        return [], track_indices, detection_indices
    # 2. 调用传入的距离函数，生成代价矩阵 (Cost Matrix)
    # 矩阵形状为: [len(track_indices), len(detection_indices)]
    cost_matrix = distance_metric_fn(tracks, detections, track_indices, detection_indices)

    # 3. 门控(Gating)：将所有超过最大允许距离的代价设为一个极大值，阻止匈牙利算法将它们连线
    cost_matrix[cost_matrix > max_distance] = max_distance + 1e-5

    #4.执行匈牙利算法
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_tracks = set(track_indices)
    unmatched_detections = set(detection_indices)

    # 5. 过滤并解析匹配结果
    for row, col in zip(row_indices, col_indices):
        track_idx = track_indices[row]
        det_idx = detection_indices[col]

        # 虽然匈牙利算法给出了最优解，但如果这个最优解的代价仍然大于我们的阈值，说明这俩根本不是同一个东西，我们必须强行拒绝 (Reject)。
        if cost_matrix[row, col] > max_distance:
            continue

        # 匹配成功，记录下来，并从未匹配集合中移除
        matches.append((track_idx, det_idx))
        unmatched_tracks.remove(track_idx)
        unmatched_detections.remove(det_idx)

    return matches, list(unmatched_tracks), list(unmatched_detections)

