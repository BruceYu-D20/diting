#!/usr/bin/python
# -*- coding: utf-8 -*-
from util.utils import *
from datasets import load_dataset, DownloadMode, DatasetDict, concatenate_datasets
import datacsv_check

'''
将音频文件处理为datasets.features.Audio
规则看README.md的2.3和2.4章节

change_audio2array.data_rootpath 是基础路径
代码会根据语言拼接change_audio2array.data_rootpath/launguage
change_audio2array.data_rootpath/launguage下会有audio_date1_date2.csv，代码会取data1到date2之间的日期文件夹
change_audio2array.data_rootpath/launguage/date1
....
change_audio2array.data_rootpath/launguage/date2
都会被读取出来
'''
def load_data(config, load_script_path):
    data_rootpath = config['change_audio2array']['data_rootpath']
    for locale, locale_config in config['change_audio2array'].items():
        # 保证locale是支持的语言
        if locale not in SUPPORT_LAUNGUAGES:
            continue
        if isinstance(locale_config, dict) and locale_config.get('enable'):
            # 拼接数据路径
            data_path = os.path.join(data_rootpath, locale)
            save_path = locale_config['save_path']
            if os.path.exists(save_path):
                raise ValueError(f"save_path {save_path} already exists, please check it.")
            print(f'load脚本位置：{load_script_path}')
            print(f'数据位置 data_path：{data_path}')
            print(f'存储位置 save_path：{save_path}')
            print(f'语言 locale：{locale}')
            user_ds = load_dataset(f'{load_script_path}',
                                   trust_remote_code=True,
                                   data_rootpath=data_path,
                                   lauguage=locale,
                                   download_mode=DownloadMode.FORCE_REDOWNLOAD,
                                   )
            
            # 1. 将datadict里的dataset取出
            user_ds = concatenate_datasets(list(user_ds.values()))
            
            # 2. 切分数据集为 train / validation / test (0.9 / 0.05 / 0.05)
            first_split = user_ds.train_test_split(test_size=0.1, shuffle=True, seed=42)
            holdout_ds = first_split['test']
            if len(holdout_ds) < 2:
                raise ValueError(
                    f"数据集样本数过少（total={len(user_ds)}, holdout={len(holdout_ds)}），"
                    "无法按 0.9/0.05/0.05 切分为 train/validation/test。"
                )
            second_split = holdout_ds.train_test_split(test_size=0.5, shuffle=True, seed=42)

            # 3. 创建 DatasetDict 对象
            dataset_dict = DatasetDict({
                'train': first_split['train'],
                'validation': second_split['train'],
                'test': second_split['test'],
            })
            print(
                f"数据集切分完成: train={len(dataset_dict['train'])}, "
                f"validation={len(dataset_dict['validation'])}, "
                f"test={len(dataset_dict['test'])}"
            )
            
            # 拼接save_path路径，save_path/20240101
            if not os.path.exists(save_path):
                # 如果save_path不存在，先创建
                os.makedirs(save_path)
            dataset_dict.save_to_disk(save_path)

def main():
    # 获取配置文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, 'tool.yaml')
    # 获取load_data.py的路径
    load_data_relative_path = os.path.join(current_dir, "../data_process/load_data.py")
    load_script_path = os.path.abspath(load_data_relative_path)
    print(f"load脚本：{load_script_path}")
    # 加载tool.yaml
    config = read_yaml(config_path)
    # 验证tool.yaml文件合法性
    valid_tool_config(config_path)
    # 验证csv文件的合法性
    datacsv_check.main(False, config)
    load_data(config, load_script_path)

if __name__ == '__main__':
    main()
