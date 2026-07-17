"""日志模块"""

import logging
import os
import sys


def setup_logger(output_dir: str) -> logging.Logger:
    """配置日志"""
    logger = logging.getLogger("deployx")
    logger.setLevel(logging.INFO)

    # 控制台输出
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    logger.addHandler(ch)

    # 文件输出
    log_path = os.path.join(output_dir, "deployx.log")
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s'
    ))
    logger.addHandler(fh)

    return logger
