#!/usr/bin/python
# -*- coding: utf-8 -*-
from util.utils import path_with_datesuffix
import os
import subprocess

def ctranslate_whisper(paths, merge_model_savepath):
    checkpoint_dir = os.path.basename(os.path.normpath(merge_model_savepath))
    ct2_merge_model_savepath = os.path.join(paths['CT2_MERGE_MODEL_SAVEPATH'], checkpoint_dir)
    os.makedirs(paths['CT2_MERGE_MODEL_SAVEPATH'], exist_ok=True)
    print(f'CTRANSFORM2: FROM | {merge_model_savepath}| ---> |{ct2_merge_model_savepath}')
    ct_cmd = [
        'ct2-transformers-converter',
        '--model', merge_model_savepath,
        '--output_dir', ct2_merge_model_savepath,
        '--force',
        '--copy_files', 'tokenizer.json', 'preprocessor_config.json',
    ]
    subprocess.run(ct_cmd, check=True)
    required_files = ['model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json']
    missing = [name for name in required_files if not os.path.isfile(os.path.join(ct2_merge_model_savepath, name))]
    if missing:
        raise RuntimeError(f"CT2转换输出不完整，缺少文件: {missing}")
    return ct2_merge_model_savepath

def main(paths: dict):
    for checkpoint_dir in sorted(os.listdir(paths['MERGE_MODEL_SAVEPATH'])):
        merge_model_savepath = os.path.join(paths['MERGE_MODEL_SAVEPATH'], checkpoint_dir)
        if os.path.isdir(merge_model_savepath):
            ctranslate_whisper(paths, merge_model_savepath)

if __name__ == '__main__':
    paths = path_with_datesuffix()
    main(paths)
