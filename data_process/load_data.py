#!/usr/bin/python
# -*- coding: utf-8 -*-
import os.path
import sys
import json
import pandas as pd
import datasets
import glob
import uuid

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from util.utils import normalize_arabic_text, sanitize_and_quantize_segments

class UserAudioConfig(datasets.BuilderConfig):
    '''
    load_datasets不能给_split_generators传参数，
    只能将参数写入到BuilderConfig中，让GeneratorBasedBuilder从config中获取参数
    '''
    def __init__(self, data_rootpath, lauguage, **kwargs):
        super(UserAudioConfig, self).__init__(**kwargs)
        self.data_rootpath = data_rootpath
        self.lauguage = lauguage

class UserAudio(datasets.GeneratorBasedBuilder):

    BUILDER_CONFIG_CLASS = UserAudioConfig

    def _info(self):
        """
        定义数据结构
        """
        return datasets.DatasetInfo(
            description="加载微调语音数据",
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    "path": datasets.Value("string"),
                    "audio": datasets.features.Audio(sampling_rate=16_000),
                    "sentence": datasets.Value("string"),
                    "locale": datasets.Value("string"),
                    "has_timestamps": datasets.Value("bool"),
                    "segments": datasets.Value("string"),
                }
            ),
        )

    def _split_generators(self, dl_manager):
        """
       根据传入的 language 参数选择相应的数据目录。
       """
        data_rootpath = self.config.data_rootpath
        lauguage = self.config.lauguage
        print(f'data_rootpath: {data_rootpath}')
        print(f'lauguage: {lauguage}')
        # 返回训练集 split，并传入数据路径和语言环境

        '''
        return [
                    datasets.SplitGenerator(
                            name=datasets.Split.TRAIN,
                            gen_kwargs={'file': 'train_data.zip'},
                    ),
                    datasets.SplitGenerator(
                            name=datasets.Split.TEST,
                            gen_kwargs={'file': 'test_data.zip'},
                    ),
            ]
        '''
        return [datasets.SplitGenerator(name=datasets.Split.TRAIN, 
                                        gen_kwargs={
                                            "path": data_rootpath, # 传入 CSV 文件所在目录
                                            "locale": lauguage, # 传入语言环境
                                        })
                ]
    
    def _generate_examples(self, path, locale):
        """读取目录下 CSV 与 JSONL 标注文件，产出统一的 7 列结构。"""
        csv_files = sorted(glob.glob(os.path.join(path, "*.csv")))
        jsonl_files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
        print(f'csv_files: {path} {csv_files}')

        for csv_file in csv_files:
            df = pd.read_csv(csv_file, header=None, delimiter='\t')
            for _, row in df.iterrows():
                unique_id = str(uuid.uuid4()).replace('-', '')
                audio_path = row[0]
                sentence = str(row[1])
                sentence_norm = normalize_arabic_text(sentence)
                yield unique_id, {
                    "id": str(unique_id),
                    "path": audio_path,
                    "audio": audio_path,
                    "sentence": sentence_norm,
                    "locale": locale,
                    "has_timestamps": False,
                    "segments": "[]",
                }

        for jsonl_file in jsonl_files:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    audio_path = row["path"]
                    raw_segments = row.get("segments")
                    has_ts = bool(row.get("has_timestamps", bool(raw_segments)))
                    cleaned_segments = []
                    if has_ts:
                        cleaned_segments = sanitize_and_quantize_segments(raw_segments)
                        if not cleaned_segments:
                            has_ts = False
                        segments_str = json.dumps(cleaned_segments, ensure_ascii=False)
                        sentence_norm = normalize_arabic_text(
                            row.get("sentence") or " ".join(s["text"] for s in cleaned_segments)
                        )
                    else:
                        segments_str = "[]"
                        sentence_norm = normalize_arabic_text(row.get("sentence", ""))

                    locale_val = row.get("locale") or locale
                    unique_id = str(uuid.uuid4()).replace('-', '')
                    yield unique_id, {
                        "id": str(unique_id),
                        "path": audio_path,
                        "audio": audio_path,
                        "sentence": sentence_norm,
                        "locale": locale_val,
                        "has_timestamps": has_ts,
                        "segments": segments_str,
                    }
