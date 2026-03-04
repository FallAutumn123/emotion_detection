# -*-coding: utf-8 -*-
"""
    @Author : Mingrui
    @E-mail : wangmingruirui@126.com
    @Date   : 2025.04
"""
import os
import sys
import torch

sys.path.append(os.getcwd())
import argparse
from basetrainer.engine import trainer
import basetrainer as basetrainer
from basetrainer.engine.launch import launch
from basetrainer.metric import accuracy_recorder
from basetrainer.callbacks import log_history, model_checkpoint, losses_recorder
from basetrainer.scheduler import build_scheduler
from basetrainer.optimizer.build_optimizer import get_optimizer
from basetrainer.utils import log, file_utils, setup_config, torch_tools
from classifier.criterion.build_criterion import get_criterion
from classifier.models import build_models
from classifier.dataloader import build_dataset
from classifier.transforms.build_transform import image_transform
from torch.utils.data import DataLoader, WeightedRandomSampler
from classifier.dataloader.balanced_classes import create_sample_weight_torch

print(basetrainer.__version__)


class ClassificationTrainer(trainer.EngineTrainer):
    """ Training Pipeline """

    def __init__(self, cfg):
        super(ClassificationTrainer, self).__init__(cfg)
        torch_tools.set_env_random_seed()
        time = file_utils.get_time()
        cfg.work_dir = os.path.join(cfg.work_dir, "_".join([cfg.net_type, str(cfg.width_mult), cfg.loss_type, time]))
        cfg.model_root = os.path.join(cfg.work_dir, "model")
        cfg.log_root = os.path.join(cfg.work_dir, "log")
        if self.is_main_process:
            file_utils.create_dir(cfg.work_dir)
            file_utils.create_dir(cfg.model_root)
            file_utils.create_dir(cfg.log_root)
            file_utils.copy_file_to_dir(cfg.config_file, cfg.work_dir)
            setup_config.save_config(cfg, os.path.join(cfg.work_dir, "setup_config.yaml"))
        self.logger = log.set_logger(level="debug",
                                     logfile=os.path.join(cfg.log_root, "train.log"),
                                     is_main_process=self.is_main_process)
        # build project
        self.build(cfg)
        self.logger.info("=" * 60)
        self.logger.info("work_dir          :{}".format(cfg.work_dir))
        self.logger.info("config_file       :{}".format(cfg.config_file))
        self.logger.info("gpu_id            :{}".format(cfg.gpu_id))
        self.logger.info("main device       :{}".format(self.device))
        self.logger.info("num_samples(train):{}".format(self.num_samples))
        self.logger.info("num_classes       :{}".format(cfg.num_classes))
        self.logger.info("mean_num          :{}".format(self.num_samples / cfg.num_classes))
        self.logger.info("=" * 60)

    def build_optimizer(self, cfg, **kwargs):
        """build_optimizer"""
        self.logger.info("build_optimizer")
        self.logger.info("optim_type:{},init_lr:{},weight_decay:{}".format(cfg.optim_type, cfg.lr, cfg.weight_decay))
        optimizer = get_optimizer(self.model,
                                  optim_type=cfg.optim_type,
                                  lr=cfg.lr,
                                  momentum=cfg.momentum,
                                  weight_decay=cfg.weight_decay)
        return optimizer

    def build_criterion(self, cfg, **kwargs):
        """build_criterion"""
        self.logger.info("build_criterion,loss_type:{},num_classes:{}".format(cfg.loss_type, cfg.num_classes))
        
        # 直接调用build_criterion.py中的get_criterion函数
        if hasattr(cfg, 'balance_strategy') and cfg.balance_strategy in ['weighted', 'combined']:
            class_counts = self._get_class_counts()
            weights = self._calculate_class_weights(class_counts, method=cfg.class_weight)
            weights = weights.to(self.device)
        else:
            weights = None
            
        return get_criterion(cfg.loss_type, cfg.num_classes, weights, device=self.device)
        
    def _get_class_counts(self):
        """获取训练集中每个类别的样本数量"""
        dataset = build_dataset.load_dataset(data_type="folder", 
                                       filename=self.cfg.train_data, 
                                       class_name=self.cfg.class_name,
                                       transform=None, 
                                       shuffle=False)
        # 使用更通用的方法统计类别数量
        class_counts = torch.zeros(len(dataset.classes))
        for _, label in dataset:
            class_counts[label] += 1
        return class_counts
        
    def _calculate_class_weights(self, class_counts, method='inverse'):
        """计算类别权重"""
        from classifier.criterion.weight_strategy import WeightStrategy
        return WeightStrategy.calculate(class_counts, method)

    def build_train_loader(self, cfg, **kwargs):
        """build_train_loader"""
        self.logger.info("build_train_loader,input_size:{}".format(cfg.input_size))
        transform = image_transform(input_size=cfg.input_size,
                                    rgb_mean=cfg.rgb_mean,
                                    rgb_std=cfg.rgb_std,
                                    trans_type=cfg.train_transform)  # 直接使用配置参数
        dataset = build_dataset.load_dataset(data_type="folder", filename=cfg.train_data, class_name=cfg.class_name,
                                             transform=transform, shuffle=False)
        cfg.num_classes = len(dataset.classes)
        cfg.classes = dataset.class_name
        
        # 使用balanced_classes.py中的方法创建权重
        labels = [label for _, label in dataset]
        sample_weights = create_sample_weight_torch(labels) if hasattr(cfg, 'balance_strategy') else None
        
        # 直接调用DataLoader而不是通过build_dataloader
        if sample_weights is not None:
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=int(len(dataset) * cfg.resample_ratio),
                replacement=True
            )
            loader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                sampler=sampler,
                num_workers=cfg.num_workers,
                pin_memory=False,
                drop_last=True
            )
        else:
            loader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=False,
                drop_last=True
            )
        
        return loader

    def build_test_loader(self, cfg, **kwargs):
        """build_test_loader"""
        self.logger.info("build_test_loader,input_size:{}".format(cfg.input_size))
        transform = image_transform(input_size=cfg.input_size,
                                    rgb_mean=cfg.rgb_mean,
                                    rgb_std=cfg.rgb_std,
                                    trans_type=cfg.test_transform)
        dataset = build_dataset.load_dataset(data_type="folder", filename=cfg.test_data, class_name=cfg.class_name,
                                             transform=transform, shuffle=False)
        loader = self.build_dataloader(dataset, cfg.batch_size, cfg.num_workers, phase="test",
                                       shuffle=False, pin_memory=False, drop_last=False, distributed=False)
        return loader

    def build_model(self, cfg, **kwargs):
        """build_model"""
        self.logger.info("build_model,net_type:{}".format(cfg.net_type))
        model = build_models.get_models(net_type=cfg.net_type, input_size=cfg.input_size, width_mult=cfg.width_mult,
                                        num_classes=cfg.num_classes, pretrained=cfg.pretrained)
        """不冻结
        # 冻结基础层参数
        for param in model.parameters():
            param.requires_grad = False
        
        # 解冻分类层参数（适配不同网络结构）
        classifier_layers = ['fc', 'classifier']
        for name, module in model.named_modules():
            if any(layer in name for layer in classifier_layers):
                for param in module.parameters():
                    param.requires_grad = True
                self.logger.info(f"解冻分类层: {name}")
        
        # 统计可训练参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"总参数量: {total_params}, 可训练参数: {trainable_params} ({(trainable_params/total_params)*100:.2f}%)")
        """
        if cfg.finetune:
            self.logger.info("finetune:{}".format(cfg.finetune))
            state_dict = torch_tools.load_state_dict(cfg.finetune)
            model.load_state_dict(state_dict)
                   
        model = self.build_model_parallel(model, cfg.gpu_id, distributed=cfg.distributed)
        return model

    def build_callbacks(self, cfg, **kwargs):
        """定义回调函数"""
        self.logger.info("build_callbacks")
        # 准确率记录回调函数
        acc_record = accuracy_recorder.AccuracyRecorder(target_names=cfg.classes,
                                                        indicator="Accuracy")
        # loss记录回调函数
        loss_record = losses_recorder.LossesRecorder(indicator="loss")
        # Tensorboard Log等历史记录回调函数
        history = log_history.LogHistory(log_dir=cfg.log_root,
                                         log_freq=cfg.log_freq,
                                         logger=self.logger,
                                         indicators=["loss", "Accuracy"],
                                         is_main_process=self.is_main_process)
        # 模型保存回调函数
        checkpointer = model_checkpoint.ModelCheckpoint(model=self.model,
                                                        optimizer=self.optimizer,
                                                        moder_dir=cfg.model_root,
                                                        epochs=cfg.num_epochs,
                                                        start_save=-1,
                                                        indicator="Accuracy",
                                                        logger=self.logger)
        # 学习率调整策略回调函数
        lr_scheduler = build_scheduler.get_scheduler(cfg.scheduler,
                                                     optimizer=self.optimizer,
                                                     lr_init=cfg.lr,
                                                     num_epochs=cfg.num_epochs,
                                                     num_steps=self.num_steps,
                                                     milestones=cfg.milestones,
                                                     num_warn_up=cfg.num_warn_up)
        callbacks = [acc_record,
                     loss_record,
                     lr_scheduler,
                     history,
                     checkpointer]
        return callbacks

    # 在ClassificationTrainer类中添加以下方法
    def on_test_end(self, logs=None):
        import numpy as np
        import torch
        # 收集测试结果
        all_outputs = []
        all_targets = []
        
        with torch.no_grad():
            for data in self.test_loader:
                inputs = data[0].to(self.device)
                labels = data[1].to(self.device)
                outputs = self.model(inputs)
                all_outputs.append(outputs.cpu().numpy())
                all_targets.append(labels.cpu().numpy())
        
        # 保存结果到文件
        output_dir = os.path.join(self.cfg.work_dir, "evaluation")
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, "y_true.npy"), np.concatenate(all_targets))
        np.save(os.path.join(output_dir, "y_score.npy"), np.concatenate(all_outputs))
        
        # 保存类别名称
        with open(os.path.join(output_dir, "class_names.txt"), 'w') as f:
            f.write('\n'.join(self.cfg.classes))
    
    # 修改run方法
    def run(self, logs: dict = {}):
        self.logger.info(f"GPU Memory Allocated: {torch.cuda.memory_allocated()/1024**2:.2f}MB")
        self.logger.info(f"GPU Memory Cached: {torch.cuda.memory_reserved()/1024**2:.2f}MB")
        super().run(logs)
        self.on_test_end()  # 添加测试结果收集


def main(cfg):
    t = ClassificationTrainer(cfg)
    return t.run()


def get_parser():
    parser = argparse.ArgumentParser(description="Training Pipeline")
    parser.add_argument("-c", "--config_file", help="configs file", default="configs/config.yaml", type=str)
    parser.add_argument('--distributed', action='store_true', help='use distributed training', default=False)
    return parser


if __name__ == "__main__":
    parser = get_parser()
    cfg = setup_config.parser_config(parser.parse_args(), cfg_updata=True)
    launch(main,
           num_gpus_per_machine=len(cfg.gpu_id),
           dist_url="tcp://127.0.0.1:28661",
           num_machines=1,
           machine_rank=0,
           distributed=cfg.distributed,
           args=(cfg,))
