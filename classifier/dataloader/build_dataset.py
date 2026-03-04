# -*-coding: utf-8 -*-
"""
# --------------------------------------------------------
# @Project: torch-image-classification-pipeline
# @Author : Mingrui
# @E-mail : wangmingruirui@126.com
# @Date   : 2025.04
# --------------------------------------------------------
"""
import numpy as np
from . import parser_imagefolder


def load_dataset(data_type,
                 filename,
                 transform,
                 class_name=None,
                 resample=False,
                 shuffle=True,
                 use_rgb=True,
                 check=False,
                 phase="train",
                 **kwargs):
    """
    :param data_type:
    :param filename:
    :param transform:
    :param resample:
    :param shuffle:
    :param check:
    :param phase:
    :param kwargs:
    :return:
    """
    if data_type.lower() == "folder":
        dataset = parser_imagefolder.ImageFolderDataset(filename,
                                                        transform=transform,
                                                        resample=resample,
                                                        class_name=class_name,
                                                        use_rgb=use_rgb,
                                                        shuffle=shuffle,
                                                        **kwargs)
    else:
        raise Exception("Error:data_type:{}".format(data_type))
    return dataset
