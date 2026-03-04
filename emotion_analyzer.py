# emotion_analyzer.py
import time
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import QVBoxLayout, QWidget
import numpy as np

from matplotlib import font_manager
# 设置字体属性
font = font_manager.FontProperties(fname="simhei.ttf")
plt.rc('font', family='sans-serif')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class EmotionAnalyzer:
    def __init__(self, window_size=60):
        """
        初始化情绪分析器
        :param window_size: 统计窗口大小（秒）
        """
        self.window_size = window_size
        self.emotion_data = []  # 存储格式：[(timestamp, emotion_label), ...]
        
    def add_emotion(self, timestamp, emotion_label):
        """
        添加新的情绪数据
        :param timestamp: 时间戳
        :param emotion_label: 情绪标签
        """
        self.emotion_data.append((timestamp, emotion_label))
        # 清理超出时间窗口的数据
        current_time = time.time()
        self.emotion_data = [(t, e) for t, e in self.emotion_data 
                            if current_time - t <= self.window_size]
        
    def get_emotion_stats(self):
        """
        获取情绪统计数据
        :return: (emotion_ratios, total_count)
        """
        if not self.emotion_data:
            return {}, 0
            
        # 统计每种情绪出现的次数
        emotion_counts = defaultdict(int)
        for _, emotion in self.emotion_data:
            emotion_counts[emotion] += 1
            
        total = sum(emotion_counts.values())
        # 计算比例
        emotion_ratios = {emotion: count/total 
                         for emotion, count in emotion_counts.items()}
        
        return emotion_ratios, total

class EmotionPlot:
    def __init__(self, parent_widget):
        """
        初始化情绪统计图表
        :param parent_widget: 父级QWidget控件
        """
        self.setup_plot(parent_widget)
        
    def setup_plot(self, parent_widget):
        """设置图表"""
        # 创建图表
        self.figure, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvas(self.figure)
        
        # 创建布局
        layout = QVBoxLayout(parent_widget)
        layout.addWidget(self.canvas)
        
    def update_plot(self, emotion_ratios, total):
        """
        更新图表显示
        :param emotion_ratios: 情绪比例字典
        :param total: 总样本数
        """
        if not emotion_ratios:  # 如果没有数据，清空图表
            self.ax.clear()
            self.ax.set_title("情绪统计 (无数据)")
            self.canvas.draw()
            return
            
        # 准备数据
        emotions = list(emotion_ratios.keys())
        ratios = list(emotion_ratios.values())
        
        # 创建双轴布局
        self.figure.clf()
        gs = self.figure.add_gridspec(1, 2, width_ratios=[2, 1])
        ax1 = self.figure.add_subplot(gs[0])
        ax2 = self.figure.add_subplot(gs[1])

        # 设置全局背景色
        self.figure.patch.set_facecolor('#e6f3ff')
        for ax in [ax1, ax2]:
            ax.set_facecolor('#e6f3ff')

        # 绘制柱状图
        bars = ax1.bar(emotions, ratios)
        colors = plt.cm.Set3(np.linspace(0, 1, len(emotions)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # 柱状图标签
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height*100:.1f}%',
                    ha='center', va='bottom')
        
        # 绘制饼状图
        wedges, texts, autotexts = ax2.pie(ratios, 
                                         labels=emotions,
                                         autopct='%1.1f%%',
                                         colors=colors,
                                         startangle=90,
                                         textprops={'fontsize': 8})
        
        # 设置标题
        ax1.set_title(f"情绪分布统计 (样本数: {total})", fontsize=10)
        ax2.set_title("比例分布", fontsize=10)
        
        # 调整布局
        plt.subplots_adjust(left=0.1, right=0.9, top=0.85, wspace=0.4)
        ax1.set_ylim(0, 1.2)
        
        # 刷新画布
        self.canvas.draw()
