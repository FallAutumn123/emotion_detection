# -*-coding: utf-8 -*-
"""
    @Author : Mingrui
    @E-mail : wangmingruirui@126.com
    @Date   : 2025.04
"""
import os
import sys
import time

sys.path.append("libs")
import argparse
import numpy as np
import torch
import cv2
from basetrainer.utils import log, setup_config
from pybaseutils import file_utils, image_utils, coords_utils
from classifier import inference
from libs.detector import Detector
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
from UI import Ui_MainWindow
from emotion_analyzer import EmotionAnalyzer, EmotionPlot
from database_handler import DatabaseHandler
import mysql.connector
from mysql.connector import Error

class Predictor(inference.Inference):
    def __init__(self, cfg):
        super(Predictor, self).__init__(cfg)
        self.detector = Detector(detect_type="face", prb_thresh=0.85, iou_thresh=0.2)

    def detect_face(self, rgb_image):
        """进行人脸检测"""
        dets, labels = self.detector.detect(rgb_image)  # dets is bbox_score
        faces = []
        if len(dets) > 0:
            boxes = dets[:, 0:4]
            boxes = coords_utils.extend_xyxy(boxes, scale=[1.1, 1.1])
            # boxes = coords_utils.get_square_bboxes(boxes, use_max=True)
            faces = image_utils.get_bboxes_crop(rgb_image, boxes)
        return faces, dets

    def predict(self, faces):
        """分类预测"""
        pred_index, pred_score = np.zeros((0,)), np.zeros((0,))
        if len(faces) > 0:
            pred_index, pred_score = self.inference(faces)
            # pred_index = self.label2class_name(pred_index)
        return pred_index, pred_score

    def task(self, image):
        faces, dets = self.detect_face(image)
        pred_index, pred_score = self.predict(faces)
        return pred_index, pred_score, dets

    def start_capture(self, video_file, save_video=None, interval=1, vis=True):
        """
        start capture video
        :param video_file: *.avi,*.mp4,... 视频文件或摄像头ID
        :param save_video: *.avi 保存视频文件路径
        :param interval: 视频抽帧间隔
        :return:
        """
        # cv2.moveWindow("test", 1000, 100)
        video_cap = image_utils.get_video_capture(video_file)
        width, height, num_frames, fps = image_utils.get_video_info(video_cap)
        if save_video:
            self.video_writer = image_utils.get_video_writer(save_video, width, height, fps)
        # freq = int(fps / detect_freq)
        count = 0
        while True:
            if count % interval == 0:
                # 设置抽帧的位置
                video_cap.set(cv2.CAP_PROP_POS_FRAMES, count)
                isSuccess, frame = video_cap.read()
                if not isSuccess:
                    break
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pred_index, pred_score, dets = self.task(image)
                image = self.show_image(image, dets, pred_score, pred_index, use_rgb=True, vis=vis, delay=10)
                frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                if save_video:
                    self.video_writer.write(frame)
            count += 1
        video_cap.release()

    def image_dir_predict(self, image_dir, out_dir=None, use_rgb=True, vis=True,):
        """
        :param image_dir: list,*.txt ,image path or directory
        :param out_dir: 保存输出结果
        :param use_rgb: 输入图片格式
        :param vis: 是否可视化识别结果
        :return:
        """
        image_list = file_utils.get_files_lists(image_dir, shuffle=False,
                                                postfix=['*.jpg', '*.jpeg', '*.png', '*.tif', "*.JPG", "*.bmp"])
        for path in image_list:
            image = image_utils.read_image(path, use_rgb=use_rgb)
            # image = image_utils.resize_image(image, size=(480, None))
            pred_index, pred_score, dets = self.task(image)
            info = "path:{} pred_index:{},pred_score:{}".format(path, pred_index, pred_score)
            print(info)
            image = self.show_image(image, dets, pred_score, pred_index, use_rgb=use_rgb, vis=vis)
            if out_dir:
                out_file = file_utils.create_dir(out_dir, None, os.path.basename(path))
                print("save result：{}".format(out_file))
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(out_file, image)

    def show_image(self, image, dets, pred_score, pred_index, use_rgb=True, delay=0, vis=True):
        image = image_utils.draw_image_detection_bboxes(image, dets, pred_score, pred_index,
                                                        class_name=self.class_name, fontScale=-1)
        if vis:
            image_utils.cv_show_image("det-result", image, use_rgb=use_rgb, delay=delay)
        return image

def get_parser():
    # 配置文件
    config_file = "work_space/mobilenet/config.yaml"
    # 模型文件
    model_file = "work_space/mobilenet/best_model1.pth"
    parser = argparse.ArgumentParser(description="Inference Argument")
    parser.add_argument("-c", "--config_file", help="configs file", default=config_file, type=str)
    parser.add_argument("-m", "--model_file", help="model_file", default=model_file, type=str)
    parser.add_argument("--device", help="cuda device id", default="cuda:0", type=str)
    parser.add_argument('--out_dir', type=str, default="output", help='save det result image')
    return parser


class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        
        try:
            self.db_handler = DatabaseHandler(
                host="localhost",
                user="root",
                password="20021124",
                database="emodb"
            )
        except Error as e:
            QMessageBox.critical(self, "数据库错误", f"连接失败: {str(e)}")

        self.model_configs = {
            "moblienet": {
                "config": "work_space/mobilenet/config.yaml",
                "model": "work_space/mobilenet/best_model.pth"
            },
            "seresnet": {
                "config": "work_space/seresnet/config.yaml",
                "model": "work_space/seresnet/best_model.pth"
            },
            "compound": {
                "config": "work_space/compound/config.yaml",
                "model": "work_space/compound/best_model1.pth"
            }
        }

        # 替换原有预测器初始化代码
        self.current_model = "moblienet"  # 默认模型
        self.update_predictor()


        # 初始化变量
        self.image_path = ""
        self.current_image = None
        self.video_capture = None
        self.timer = QTimer()
        self.is_camera = False

        # 添加时间计数器
        self.last_detection_time = 0  # 上次检测的时间
        self.detection_interval = 5  # 检测间隔（秒）

        # 添加结果保存相关变量
        self.output_dir = "output"
        self.result_count = 0  # 用于生成递增的文件名

        # 创建输出目录
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 初始化表格
        self.init_table()

        # 添加情绪分析器
        self.emotion_analyzer = EmotionAnalyzer(window_size=600)  # 10分钟的统计窗口
        
        # 创建情绪统计图表
        self.emotion_plot = EmotionPlot(self.ui.widget_plot)
        
        # 添加更新图表的定时器
        self.plot_timer = QTimer()
        self.plot_timer.timeout.connect(self.update_emotion_plot)
        self.plot_timer.start(1000)  # 每秒更新一次图表
        
        # 连接信号和槽
        self.ui.pushButton_img.clicked.connect(self.select_image)
        self.ui.pushButton_dir.clicked.connect(self.select_directory)
        self.ui.pushButton_video.clicked.connect(self.select_video)
        self.ui.pushButton_camera.clicked.connect(self.toggle_camera)
        self.ui.pushButton_Start.clicked.connect(self.start_detection)
        self.timer.timeout.connect(self.update_frame)
        self.ui.pushButton_moblienet.clicked.connect(lambda: self.switch_model("moblienet"))
        self.ui.pushButton_seresnet.clicked.connect(lambda: self.switch_model("seresnet"))
        self.ui.pushButton_compound.clicked.connect(lambda: self.switch_model("compound"))

    def init_table(self):
        """初始化结果表格"""
        # 设置表格列标题
        headers = ["时间", "检测框", "置信度", "表情类别", "表情得分"]
        self.ui.tableWidget_info.setColumnCount(len(headers))
        self.ui.tableWidget_info.setHorizontalHeaderLabels(headers)
        # 自动调整列宽
        self.ui.tableWidget_info.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Fixed)
        # 添加更新方法
    def update_predictor(self):
        config = self.model_configs[self.current_model]["config"]
        model = self.model_configs[self.current_model]["model"]
        args = self.get_updated_args(config, model)
        self.cfg = setup_config.parser_config(args, cfg_updata=False)
        self.predictor = Predictor(self.cfg)

        self.cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.predictor = Predictor(self.cfg)

        # 添加参数更新方法
    def get_updated_args(self, config_file, model_file):
        parser = get_parser()
        args = parser.parse_args([])
        args.config_file = config_file
        args.model_file = model_file
        return args

    def switch_model(self, model_name):
        if model_name in self.model_configs:
            self.current_model = model_name
            self.update_predictor()
            QMessageBox.information(self, "模型切换", f"已切换到 {model_name} 模型")
        else:
            QMessageBox.warning(self, "错误", "无效的模型配置")

    def save_result(self, image, dets, pred_score, pred_index):
        # 确保参数名统一为result_image
        # 修改所有调用save_result的地方，例如：
        # 原调用：self.save_result(image, ...)
        # 改为：self.save_result(result_image=image, ...)
        """保存检测结果"""
        # 生成时间戳
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())

        # 保存图像结果
        image_name = f"{timestamp}_{self.result_count}.jpg"
        image_path = os.path.join(self.output_dir, image_name)
        cv2.imwrite(image_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        # 保存检测结果到CSV
        result_file = os.path.join(self.output_dir, "detection_results.csv")
        with open(result_file, "a", encoding="utf-8") as f:
            for det, score, idx in zip(dets, pred_score, pred_index):
                class_name = self.predictor.class_name[idx]
                # 写入：时间戳,检测框坐标,置信度,表情类别,表情得分
                f.write(f"{timestamp},{det[0]:.2f},{det[1]:.2f},{det[2]:.2f},{det[3]:.2f},{det[4]:.4f},{class_name},{score:.4f}\n")
                
                # 新增数据库存储
                try:
                    self.db_handler.insert_record(
                        timestamp=timestamp,
                        bbox=f"{det[0]:.2f},{det[1]:.2f},{det[2]:.2f},{det[3]:.2f}",
                        confidence=det[4],
                        emotion=class_name,
                        emotion_score=score
                    )
                except mysql.connector.Error as e:  # 使用完整引用路径
                    QMessageBox.warning(self, "存储错误", f"数据库写入失败: {str(e)}")

        self.result_count += 1
        return timestamp

    def update_result_table(self, timestamp, dets, pred_score, pred_index):
        """更新结果表格"""
        # 在表格顶部插入新行
        self.ui.tableWidget_info.insertRow(0)

        for i, (det, score, idx) in enumerate(zip(dets, pred_score, pred_index)):
            # 时间
            self.ui.tableWidget_info.setItem(0, 0,
                QtWidgets.QTableWidgetItem(timestamp))

            # 检测框坐标
            bbox_text = f"({det[0]:.1f}, {det[1]:.1f}, {det[2]:.1f}, {det[3]:.1f})"
            self.ui.tableWidget_info.setItem(0, 1,
                QtWidgets.QTableWidgetItem(bbox_text))

            # 置信度
            self.ui.tableWidget_info.setItem(0, 2,
                QtWidgets.QTableWidgetItem(f"{det[4]:.4f}"))

            # 表情类别
            class_name = self.predictor.class_name[idx]
            self.ui.tableWidget_info.setItem(0, 3,
                QtWidgets.QTableWidgetItem(class_name))

            # 表情得分
            self.ui.tableWidget_info.setItem(0, 4,
                QtWidgets.QTableWidgetItem(f"{score:.4f}"))

        # 限制表格最大显示行数（例如显示最近50条记录）
        max_rows = 50
        while self.ui.tableWidget_info.rowCount() > max_rows:
            self.ui.tableWidget_info.removeRow(max_rows)

    def select_image(self):
        """选择图片文件"""
        # 如果正在进行视频/摄像头检测，先停止
        self.stop_video_capture()

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)")
        if file_path:
            self.image_path = file_path
            self.ui.label_img_path.setText(os.path.basename(file_path))
            self.show_image(file_path)

    def select_directory(self):
        """选择图片目录"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择图片目录")
        if dir_path:
            self.ui.label_dir_path.setText(os.path.basename(dir_path))
            self.process_image_directory(dir_path)

    def process_image_directory(self, dir_path):
        """处理图片目录"""
        self.predictor.image_dir_predict(dir_path, out_dir=self.output_dir)
        QMessageBox.information(self, "完成", "图片批量处理完成！")

    def select_video(self):
        """选择视频文件"""
        # 如果正在进行视频/摄像头检测，先停止
        self.stop_video_capture()

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov)")
        if file_path:
            self.is_camera = False
            self.image_path = file_path
            self.ui.label_video_path.setText(os.path.basename(file_path))
            self.start_video_capture(file_path)

    def toggle_camera(self):
        """切换摄像头状态"""
        if self.video_capture is None:
            # 开启摄像头
            self.is_camera = True
            self.start_video_capture(0)  # 0表示默认摄像头
            self.ui.label_img_path.setText("摄像头实时检测中...")
        else:
            # 关闭摄像头
            self.stop_video_capture()
            self.ui.label_img_path.setText("")

    def start_video_capture(self, source):
        """启动视频/摄像头捕获"""
        self.video_capture = cv2.VideoCapture(source)
        if not self.video_capture.isOpened():
            QMessageBox.warning(self, "错误", "无法打开视频源！")
            return

        # 重置检测时间
        self.last_detection_time = 0

        # 启动定时器，定时更新画面
        self.timer.start(30)  # 30ms刷新一次，约33fps

    def stop_video_capture(self):
        """停止视频/摄像头捕获"""
        if self.video_capture is not None:
            self.timer.stop()
            self.video_capture.release()
            self.video_capture = None

    def update_frame(self):
        """更新视频帧"""
        if self.video_capture is None:
            return

        ret, frame = self.video_capture.read()
        if not ret:
            if not self.is_camera:
                self.stop_video_capture()
                QMessageBox.information(self, "提示", "视频播放完毕")
            return

        # 转换颜色空间
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        current_time = time.time()
        if self.is_camera:  # 如果是摄像头模式
            # 检查是否达到检测间隔
            if current_time - self.last_detection_time >= self.detection_interval:
                # 进行检测
                pred_index, pred_score, dets = self.predictor.task(image)
                # 更新上次检测时间
                self.last_detection_time = current_time

                # 更新情绪统计数据
                for idx in pred_index:
                    emotion_label = self.predictor.class_name[idx]
                    self.emotion_analyzer.add_emotion(current_time, emotion_label)
                
                # 在图像上绘制检测结果
                result_image = self.predictor.show_image(image, dets, pred_score,
                                                       pred_index, use_rgb=True, vis=False)

                # 保存结果并获取时间戳
                timestamp = self.save_result(result_image, dets, pred_score, pred_index)

                # 更新界面显示和结果表格
                self.show_detection_result(result_image, dets, pred_score, pred_index, timestamp)
            else:
                # 不进行检测，只显示原始图像
                self.show_detection_result(image, [], [], [], None)
        else:  # 如果是视频模式
            pred_index, pred_score, dets = self.predictor.task(image)
            result_image = self.predictor.show_image(image, dets, pred_score,
                                                   pred_index, use_rgb=True, vis=False)

            # 保存结果并获取时间戳
            timestamp = self.save_result(result_image, dets, pred_score, pred_index)

            # 更新界面显示和结果表格
            self.show_detection_result(result_image, dets, pred_score, pred_index, timestamp)

    def show_detection_result(self, image, dets, pred_score, pred_index, timestamp=None):
        """显示检测结果"""
        height, width, channel = image.shape
        bytes_per_line = 3 * width
        q_image = QImage(image.data, width, height,
                        bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.ui.label_img.size(),
                                    QtCore.Qt.KeepAspectRatio)
        self.ui.label_img.setPixmap(scaled_pixmap)

        # 更新结果表格
        if timestamp:
            self.update_result_table(timestamp, dets, pred_score, pred_index)

    def start_detection(self):
        """开始检测（针对单张图片）"""
        if self.video_capture is not None:
            QMessageBox.warning(self, "警告", "请先停止视频/摄像头检测！")
            return

        if self.current_image is None:
            QMessageBox.warning(self, "警告", "请先选择图片！")
            return

        # 进行预测
        pred_index, pred_score, dets = self.predictor.task(self.current_image)

        # 显示结果
        result_image = self.predictor.show_image(self.current_image.copy(),
                                               dets, pred_score, pred_index,
                                               use_rgb=True, vis=False)

        # 保存结果并获取时间戳
        timestamp = self.save_result(result_image, dets, pred_score, pred_index)

        # 显示检测结果
        self.show_detection_result(result_image, dets, pred_score, pred_index, timestamp)

    def closeEvent(self, event):
        """窗口关闭事件"""
        self.stop_video_capture()
        event.accept()

    def show_image(self, image_path):
        """在界面上显示图片"""
        image = cv2.imread(image_path)
        self.current_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, channel = self.current_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(self.current_image.data, width, height,
                        bytes_per_line, QImage.Format_RGB888)

        # 调整图片大小以适应label
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.ui.label_img.size(),
                                    QtCore.Qt.KeepAspectRatio)
        self.ui.label_img.setPixmap(scaled_pixmap)

    def update_emotion_plot(self):
        """更新情绪统计图表"""
        emotion_ratios, total = self.emotion_analyzer.get_emotion_stats()
        self.emotion_plot.update_plot(emotion_ratios, total)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
