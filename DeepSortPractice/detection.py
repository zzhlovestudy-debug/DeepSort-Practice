import numpy as np

class Detection:
    """
    包装单次检测的结果，包含边界框、置信度以及 ReID 特征。
    """
    def __init__(self,ltwh, confidence, feature):
        self.ltwh = np.asarray(ltwh, dtype=float)  # [top_left_x, top_left_y, width, height]
        self.confidence = float(confidence)  # 检测置信度
        self.feature = np.asarray(feature, dtype=np.float32)  # 深度学习模型提取的特征向量 (如 512 维)

    def to_xyah(self):
        """
        将[x, y, w, h]
        转换为卡尔曼滤波所需的[center_x, center_y, aspect_ratio, height]
        """
        ret = self.ltwh.copy()
        ret[:2] += ret[2:]/2
        ret[2] /= ret[3]
        return ret