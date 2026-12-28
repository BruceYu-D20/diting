#!/usr/bin/python
# -*- coding: utf-8 -*-
import os.path
import json
from util.utils import *
import glob
import pandas as pd

'''
本脚本用于校验csv文件，规则如下：
- 数据csv文件必须以 **audio_** 开头。例如audio_20240101_20240103.csv
- 数据csv文件必须包含两个日期，分别代表开始时间和结束时间，格式为yyyyMMdd，两个日期中间用_分隔
- 数据csv文件的第一个日期必须小于等于第二个日期。例如audio_20240101_20240101.csv和audio_20240101_20240103.csv都是合法文件名
- 数据csv文件的两个日期区间，必须有可以匹配的日期数据文件夹。例如audio_20240101_20240103.csv可以匹配出20240101、20240102、20240103的语音文件夹
- 数据csv文件的path字段，path必须存在且是一个文件
- 数据csv文件的path字段，path必须在可以匹配的日期数据文件夹内
- 可以匹配的日期数据文件夹内所有语音文件，必须在数据csv文件的path字段中
'''

# loaddata csv/jsonl 文件校验
def check_audiocsv(config):
    date_pattern = re.compile(r'\d{8}')  # yyyyMMdd 日期格式

    data_rootpath = config['change_audio2array']['data_rootpath']
    for locale, locale_config in config['change_audio2array'].items():
        if locale not in SUPPORT_LAUNGUAGES:
            continue
        if isinstance(locale_config, dict) and locale_config.get('enable'):
            all_dates = []
            data_path = os.path.join(data_rootpath, locale)
            manifest_files = sorted(
                glob.glob(os.path.join(data_path, "*.csv"))
                + glob.glob(os.path.join(data_path, "*.jsonl"))
            )

            for manifest_file in manifest_files:
                manifest_file = Path(manifest_file).as_posix()
                filename = os.path.basename(manifest_file)
                extension = os.path.splitext(filename)[1].lower()
                name_without_extension = os.path.splitext(filename)[0]
                print(f"标注文件名称：{filename}")
                if not filename.startswith("audio_"):
                    raise Exception(f"标注文件名必须以'audio_'开头: {filename}")

                dates = date_pattern.findall(name_without_extension)
                if len(dates) != 2:
                    raise ValueError(f"文件名 '{filename}' 没有包含正确的两个日期（yyyyMMdd格式）。")

                date1_str, date2_str = dates
                try:
                    date1 = datetime.strptime(date1_str, '%Y%m%d')
                except Exception:
                    raise ValueError(f"文件名 '{filename}' 中第一个日期格式不正确。正确格式yyyyMMDD")
                try:
                    date2 = datetime.strptime(date2_str, '%Y%m%d')
                except Exception:
                    raise ValueError(f"文件名 '{filename}' 中第二个日期格式不正确。正确格式yyyyMMDD")
                if date1 > date2:
                    raise ValueError(f"文件名 '{filename}' 中第一个日期大于第二个日期。")

                for prev_start, prev_end, prev_filename in all_dates:
                    if (date1 <= prev_end) and (prev_start <= date2):
                        raise ValueError(f"文件 '{prev_filename}' 和文件 '{filename}' 的日期范围有交集。")
                all_dates.append((date1, date2, filename))

                folders = [f for f in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, f))]
                folder_in_date1_date2 = []
                for folder in folders:
                    try:
                        folder_date = datetime.strptime(folder, '%Y%m%d')
                    except ValueError:
                        print(f"文件夹名 '{folder}' 不是有效的日期格式。")
                        continue
                    if folder_date >= date1 and folder_date <= date2:
                        folder_in_date1_date2.append(folder)

                if not folder_in_date1_date2:
                    raise ValueError(f"标注文件 {manifest_file} 中日期范围没有对应的文件夹。")
                match_folder_str = ",".join(folder_in_date1_date2)
                print(f'匹配的语音数据文件夹 {manifest_file}： {match_folder_str}')

                valid_paths = set()
                for folder in folder_in_date1_date2:
                    folder_path = os.path.join(data_path, folder)
                    for root, dirs, files in os.walk(folder_path):
                        for file in files:
                            valid_paths.add(Path(os.path.join(root, file)).as_posix())

                def _check_audio_path(audio_path):
                    if not audio_path or not os.path.exists(audio_path):
                        raise FileNotFoundError(f'标注文件 {manifest_file},{audio_path} 路径不存在')
                    if not os.path.isfile(audio_path):
                        raise ValueError(f"标注文件 '{manifest_file}': {audio_path}不是文件")
                    if Path(audio_path).as_posix() not in valid_paths:
                        raise ValueError(f"标注文件 '{manifest_file}': {audio_path}不在匹配的文件夹中")

                recorded_paths = set()
                if extension == ".csv":
                    audio_df = pd.read_csv(manifest_file, header=None, delimiter='\t').fillna('')
                    for idx, row in audio_df.iterrows():
                        try:
                            audio_path = row[0]
                            sentence = row[1]
                            _check_audio_path(audio_path)
                            if sentence == '' or sentence is None or sentence == 'nan' or str(sentence).strip() == '':
                                raise ValueError(f"标注文件 '{manifest_file}': {audio_path} 中sentence不能为空")
                            recorded_paths.add(Path(audio_path).as_posix())
                        except Exception:
                            print(f'error format transcription or audio_path in csv file {manifest_file} at line {idx+1}')
                            raise
                else:
                    with open(manifest_file, 'r', encoding='utf-8') as f:
                        for line_no, line in enumerate(f, start=1):
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                row = json.loads(line)
                                if not isinstance(row, dict):
                                    raise ValueError(f"第 {line_no} 行不是 JSON 对象")
                                audio_path = row["path"]
                                _check_audio_path(audio_path)
                                if row.get("has_timestamps"):
                                    if not sanitize_and_quantize_segments(row.get("segments")):
                                        raise ValueError(f"标注文件 '{manifest_file}': {audio_path} 的带时间戳 segments 为空或无效")
                                else:
                                    sentence = row.get("sentence")
                                    if sentence is None or str(sentence).strip() in ('', 'nan'):
                                        raise ValueError(f"标注文件 '{manifest_file}': {audio_path} 中sentence不能为空")
                                recorded_paths.add(Path(audio_path).as_posix())
                            except json.JSONDecodeError as e:
                                raise ValueError(f"标注文件 '{manifest_file}' 第 {line_no} 行 JSON 解析失败: {e}") from e
                            except KeyError as e:
                                raise ValueError(f"标注文件 '{manifest_file}' 第 {line_no} 行缺少字段 {e}") from e

                for valid_path in sorted(valid_paths):
                    if valid_path not in recorded_paths:
                        raise ValueError(f"标注文件 '{manifest_file}': {valid_path}不在标注中或查看是否是匹配的语音数据文件夹中的语音")

def main(check_yaml=True, config=None):
    # 获取配置文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, 'tool.yaml')
    # 读取配置文件
    if config == None:
        config = read_yaml(config_path)
    # 验证配置文件合法性
    if check_yaml:
        valid_tool_config(config_path)
    # 检验csv文件名的合法性
    check_audiocsv(config)
    print(f'语音数据csv文件校验合法')

if __name__ == '__main__':
    main()
