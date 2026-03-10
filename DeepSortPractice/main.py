import cv2
import torch
import numpy as np
import torchvision.models as models
import torchvision.transforms as transforms
from ultralytics import YOLO
from kalman_filter import KalmanFilter
from track import Track
from detection import Detection
from tracker import Tracker

class FeatureExtractor:
    """
    外观特征提取器 (ReID 模型)。
    这里为了保证代码的普适性并能直接运行，我们使用 PyTorch 官方预训练的 ResNet18。
    在真正的工业级自动驾驶或安防中，这里通常会替换为在 Market1501 / DukeMTMC 数据集上
    专门训练过的 OSNet 或轻量级 CNN 模型。
    """

    def __init__(self):
        # 自动检测使用 GPU (CUDA) 还是 CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[*] ReID Feature Extractor 正在使用设备: {self.device}")

        # 加载预训练的 ResNet18
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # 截断分类头：去掉最后的全连接层(fc)，保留前面的特征提取层(avgpool及之前)
        # 这样它的输出就是一个 512 维的纯特征向量，而不是类别概率
        self.model = torch.nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
        self.model.eval()  # 切换到推理模式，冻结 BatchNorm 等

        # 图像预处理流水线，严格对齐 PyTorch 官方模型的训练输入标准
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),  # DeepSORT 和 ReID 模型最常用的行人分辨率 (高128, 宽64)
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self,img_crop):
        """输入裁剪出的目标图片，输出 512 维的一维 NumPy 特征向量"""
        # 防止因边界越界导致的空裁剪图像引发程序崩溃
        if img_crop.size == 0:
            return np.zeros(512, dtype=np.float32)

        # OpenCV 默认读取的是 BGR 格式，而 PyTorch 模型通常使用 RGB 格式训练
        img_rgb = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)

        # 执行预处理，并增加 batch 维度 (C, H, W) -> (1, C, H, W)
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feature = self.model(img_tensor)

        # 降维：[1, 512, 1, 1] -> [512]，并搬回 CPU 转为 NumPy 数组
        return feature.squeeze().cpu().numpy()

def main_1():
    # 1. 初始化所有核心组件
    print("[*] 正在加载 YOLOv8 检测模型...")
    # yolov8n.pt 是最轻量级的 nano 版本，速度极快。运行时若没有会自动下载。
    yolo_detector = YOLO('yolov8n.pt')

    print("[*] 正在加载 ReID 特征提取模型...")
    extractor = FeatureExtractor()

    print("[*] 正在初始化 DeepSORT Tracker...")
    # 初始化我们亲手写的 Tracker。外观阈值 0.2，最大丢失容忍 30 帧，需连续确认 3 帧
    tracker = Tracker(max_cosine_distance=0.2, max_age=30, n_init=3)

    # 2. 打开视频输入流
    # 请确保同目录下有一个名为 test_video.mp4 的测试视频，或者你也可以传入 0 调用电脑摄像头
    video_path = "data/test_video.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] 错误: 无法打开视频 {video_path}")
        return
    # (可选) 初始化视频输出流，将跟踪结果保存为 mp4
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('data/output_tracking.mp4', fourcc, fps, (width, height))

    print("[*] 开始视频推理与目标跟踪...")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[*] 视频处理完毕。")
            break

        frame_idx += 1
        # ---------------------------------------------------------
        # 步骤 A: 目标检测 (YOLOv8)
        # classes=[0] 表示只检测 COCO 数据集中的第 0 类 (行人 person)
        # verbose=False 用于关闭终端里每帧疯狂刷屏的 YOLO 打印信息
        # ---------------------------------------------------------
        results = yolo_detector(frame, classes=[0], verbose=False)[0]

        detections = []
        # 遍历 YOLO 输出的所有边界框
        for box in results.boxes:
            # 提取包围框坐标和置信度
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].item()

            # 过滤掉置信度极低的垃圾框，防止污染 Tracker 状态机
            if conf < 0.4:
                continue

            # 将 [左上角x, 左上角y, 右下角x, 右下角y] 转换为 DeepSORT 期望的 tlwh 格式
            ltwh = [x1, y1, x2 - x1, y2 - y1]

            # ---------------------------------------------------------
            # 步骤 B: 外观特征提取 (ReID)
            # ---------------------------------------------------------
            # 从原图中把这个行人的矩形区域裁剪下来
            # 注意：OpenCV 的切片是 frame[y_min:y_max, x_min:x_max]
            crop = frame[int(y1):int(y2), int(x1):int(x2)]

            # 送入 ResNet18 提取 512 维的深度特征
            feature = extractor.extract(crop)

            # 将物理坐标、置信度和外观特征打包成一个 Detection 对象，送入候车室
            detections.append(Detection(ltwh, conf, feature))

        # ---------------------------------------------------------
        # 步骤 C: DeepSORT 核心跟踪调度
        # ---------------------------------------------------------
        # 1. 让所有的 Track 用卡尔曼滤波预测自己当前帧的位置
        tracker.predict()
        # 2. 结合特征和 IoU，将刚刚包装好的 detections 匹配给对应的 Track
        tracker.update(detections)

        # ---------------------------------------------------------
        # 步骤 D: 可视化渲染 (画框、画 ID)
        # ---------------------------------------------------------
        for track in tracker.tracks:
            # 【重要拦截】：只渲染“已确认(Confirmed)”并且“当前帧没跟丢”的轨迹！
            # 如果 time_since_update > 1，说明它此刻在画面里被遮挡了，我们在脑补它的位置，所以不画出来。
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            # 拿到卡尔曼滤波器平滑修正后的包围框坐标
            x, y, w, h = track.to_ltwh()
            track_id = track.track_id

            # 绘制绿色边界框
            cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)

            # 绘制带有底色的 ID 标签板，让文字更清晰
            label = f"ID: {track_id}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (int(x), int(y) - label_h - 10), (int(x) + label_w, int(y)), (0, 255, 0), -1)
            cv2.putText(frame, label, (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # 实时显示画面
        cv2.imshow("Orthodox DeepSORT Engine", frame)

        # 将绘制好的当前帧写入视频文件
        out.write(frame)

        # 按 'q' 键可提前退出程序
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[*] 收到退出信号，正在终止流...")
            break

        # 3. 释放资源与清理
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("[*] 跟踪结束，结果已保存至 output_tracking.mp4")


def main_2():
    # 1. 初始化所有核心组件
    print("[*] 正在加载 YOLOv8 检测模型...")
    yolo_detector = YOLO('yolov8n.pt')

    print("[*] 正在加载 ReID 特征提取模型...")
    extractor = FeatureExtractor()

    print("[*] 正在初始化 DeepSORT Tracker...")
    tracker = Tracker(max_cosine_distance=0.2, max_age=30, n_init=3)

    # ---------------------------------------------------------
    # 核心修改 1：将输入源从视频文件路径改为电脑自带摄像头的设备索引号 (0)
    # 如果你的电脑外接了其他 USB 摄像头，这里可以尝试改成 1 或 2
    # ---------------------------------------------------------
    print("[*] 正在呼叫系统摄像头...")
    cap = cv2.VideoCapture(0)

    # 针对部分 Mac/Windows 摄像头的兼容性设置 (可选，但推荐)
    # 强制让摄像头以较高的分辨率和帧率捕获，效果更好
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[!] 错误: 无法打开摄像头，请检查系统权限设置！")
        return

    # 【删除了视频录制对象 VideoWriter 的初始化代码】

    print("[*] 摄像头已开启！开始实时目标跟踪... (按 'q' 键退出)")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] 警告: 无法从摄像头读取画面，可能设备被拔出或独占。")
            break

        frame_idx += 1

        # A: 目标检测 (YOLOv8)
        results = yolo_detector(frame, classes=[0], verbose=False)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].item()

            if conf < 0.4:
                continue

            ltwh = [x1, y1, x2 - x1, y2 - y1]

            # 解决摄像头画面边缘可能越界的极小概率崩溃问题
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(frame.shape[1], int(x2)), min(frame.shape[0],
                                                                                                 int(y2))
            crop = frame[y1:y2, x1:x2]

            feature = extractor.extract(crop)
            detections.append(Detection(ltwh, conf, feature))

        # C: DeepSORT 核心跟踪调度
        tracker.predict()
        tracker.update(detections)

        # D: 可视化渲染
        for track in tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            x, y, w, h = track.to_ltwh()
            track_id = track.track_id

            cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)

            label = f"ID: {track_id}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (int(x), int(y) - label_h - 10), (int(x) + label_w, int(y)), (0, 255, 0), -1)
            cv2.putText(frame, label, (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # 实时显示画面
        # 很多前置摄像头拍出来是镜像的，加上 cv2.flip 看起来会更像照镜子，更自然
        cv2.imshow("Real-Time DeepSORT", cv2.flip(frame, 1))

        # 【删除了 out.write(frame) 写入文件的代码】

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[*] 收到退出信号，正在关闭摄像头...")
            break

    # 3. 释放资源与清理
    cap.release()
    # 【删除了 out.release() 的代码】
    cv2.destroyAllWindows()
    print("[*] 程序已安全退出。")

if __name__ == "__main__":
    main_2()





