#!/usr/bin/python
# -*- coding: utf-8 -*-
from datasets import load_from_disk, concatenate_datasets, DatasetDict, Audio
from api.data_process import data_process
from util.utils import (
    parse_core_config, _dir_sufix, check_exists_sign, create_sign_begin, format_print,
    check_exists_dp_ready_flag, create_dp_ready_flag, normalize_arabic_text,
)
from transformers import WhisperProcessor
import os
import shutil
from pathlib import Path
import api.data_process as dp
from data_process.concatenate_data_process import concatenate_data_process
from util.utils import path_with_datesuffix
from util.features import logger, setup_logging
'''
此类用 ft.py ft_multi_gpu.py调用
用于读取core/core.yaml中配置的数据集路径和子集，
并最终返回数据集
'''
    
_current_file_name = os.path.basename(__file__)

# ===== 离线预处理脚本 =====
def _prepare_dataset(batch, processor, index):
    audio = batch["audio"]

    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    sentence = normalize_arabic_text(batch["sentence"])
    processor.tokenizer.set_prefix_tokens(batch["locale"])
    batch["labels"] = processor.tokenizer(sentence).input_ids

    if index == 0:
        logger.info(
            "\n========== 第一条预处理样本 ==========\n"
            f"locale: {batch['locale']}\n"
            f"原始 sentence: {batch['sentence']}\n"
            f"归一化 sentence: {sentence}\n"
            f"音频采样率: {audio['sampling_rate']}\n"
            f"音频采样点数: {len(audio['array'])}\n"
            f"input_features 形状: {len(batch['input_features'])} x "
            f"{len(batch['input_features'][0])}\n"
            f"label IDs: {batch['labels']}\n"
            f"label tokens: {processor.tokenizer.convert_ids_to_tokens(batch['labels'])}\n"
            f"labels 解码（保留特殊 token）: "
            f"{processor.tokenizer.decode(batch['labels'], skip_special_tokens=False)}\n"
            f"labels 解码（去掉特殊 token）: "
            f"{processor.tokenizer.decode(batch['labels'], skip_special_tokens=True)}\n"
            "======================================\n"
        )

    return batch

def main(paths):

    format_print(_current_file_name, f"离线预处理模块,接收到路径参数: \n {paths} ")
    model_path = paths["MODEL_PATH"]
    save_path = paths["OFFLINE_DATA_PREPROCESS_PATH"]
    setup_logging(paths["FT_LOG_PATH"])

    processor = WhisperProcessor.from_pretrained(
        model_path,
        task="transcribe",
    )
    format_print(_current_file_name, f"加载模型，模型路径: {model_path}")
    # 当前类中：继承自data_process的fetch_data_process类，负责加载原始数据集
    dp_instance = concatenate_data_process()
    format_print(_current_file_name, f"开始合并core.yaml中配置的数据集和split...")
    common_voice = dp.fetch_ftdata(dp_instance)

    format_print(_current_file_name, f"离线数据处理模块,开始处理数据...")
    common_voice = common_voice.map(
        lambda batch, index: _prepare_dataset(batch, processor, index),
        remove_columns=common_voice.column_names["train"],
        with_indices=True,
        load_from_cache_file=False,
        desc="offline prepare whisper features",
    )
    
    format_print(_current_file_name, f"离线数据处理模块,数据处理完成，开始保存: {save_path}")
    common_voice.save_to_disk(save_path)
    format_print(_current_file_name, f"离线数据处理模块,保存数据完成，路径: {save_path}")

    return save_path


def ensure_offline_dataset(paths):
    save_path = paths['OFFLINE_DATA_PREPROCESS_PATH']
    if check_exists_dp_ready_flag() and os.path.isfile(os.path.join(save_path, 'dataset_dict.json')):
        format_print(_current_file_name, f'复用完整预处理缓存: {save_path}')
        return save_path
    if os.path.exists(save_path):
        format_print(_current_file_name, f'清理不完整预处理缓存: {save_path}')
        shutil.rmtree(save_path)
    main(paths)
    create_dp_ready_flag()
    return save_path


if __name__ == '__main__':
    if not check_exists_sign():
        create_sign_begin()
    paths = path_with_datesuffix()
    print(f'offline_ft_data_process.py: paths: \n {paths} ')
    main(paths)
