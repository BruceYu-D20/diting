#!/usr/bin/python
# -*- coding: utf-8 -*-
import os
from datetime import datetime
import time
import functools
import math
import re
import unicodedata
import yaml
import json
from pathlib import Path

'''
支持的语言列表
再change_audio2array.py处理数据时，会验证配置
'''
SUPPORT_LAUNGUAGES = ['ar', 'en', 'he', 'zh']

'''
获取当天时间.当前时间对当天零点的秒数
'''
@functools.lru_cache(maxsize=1)
def _dir_sufix():
    current_date = datetime.now().strftime('%Y%m%d')
    current_time = int(time.time()) % 86400
    suffix = f"{current_date}.{current_time}"
    # suffix = '20240902.2790'
    return suffix

def create_sign_begin():
    config = parse_core_config()
    suffix = _dir_sufix()
    # 将suffix，写入文件sign.txt
    with open(config['sign_path'], 'w') as f:
        f.write(suffix)

def check_exists_sign():
    config = parse_core_config()
    return os.path.exists(config['sign_path'])

def del_sign_last():
    config = parse_core_config()
    # 删除当前目录下的sign.txt文件
    if os.path.exists(config['sign_path']):
        os.remove(config['sign_path'])

# 数据预处理：完成后创建ft_dataset_cache.ready
def create_dp_ready_flag():
    config = parse_core_config()
    ready_flag_path = config['data_process_path']
    with open(ready_flag_path, 'w') as f:
        f.write('ready')

# 数据预处理：检查ft_dataset_cache.ready是否存在
def check_exists_dp_ready_flag():
    config = parse_core_config()
    ready_flag_path = config['data_process_path']
    return os.path.exists(ready_flag_path)

# 数据预处理：任务完成后删除ft_dataset_cache.ready
def remove_dp_ready_flag():
    config = parse_core_config()
    ready_flag_path = config['data_process_path']
    if os.path.exists(ready_flag_path):
        os.remove(ready_flag_path)


def remove_incomplete_dp_ready_flag(paths):
    dataset_dict_path = os.path.join(
        paths['OFFLINE_DATA_PREPROCESS_PATH'], 'dataset_dict.json'
    )
    if check_exists_dp_ready_flag() and not os.path.isfile(dataset_dict_path):
        remove_dp_ready_flag()


def find_last_n_checkpoint(n: int):
    checkpoint_dirs = os.listdir(path_with_datesuffix()["CT2_MERGE_MODEL_SAVEPATH"])
    checkpoint_ids = [int(checkpoint_dir.split('-')[1]) for checkpoint_dir in checkpoint_dirs]
    # 保留checkpoint中最大的n个数
    checkpoint_ids = sorted(checkpoint_ids, reverse=True)[:n]
    last_n_checkpoint = [f'checkpoint-{checkpoint_id}' for checkpoint_id in checkpoint_ids]
    return last_n_checkpoint

_ARABIC_INVISIBLE_RE = re.compile(r'[\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]')
_ARABIC_FE70_RE = re.compile(r'[\uFE70-\uFE7F]')
_ARABIC_DIACRITICS_RE = re.compile(
    r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED\u08D3-\u08FF]'
)
_ARABIC_DIGITS_TABLE = str.maketrans(
    '\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669'
    '\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9',
    '01234567890123456789',
)
_ARABIC_ALEF_RE = re.compile(r'[\u0622\u0623\u0625\u0671]')
_TATWEEL = '\u0640'
_WHITESPACE_RE = re.compile(r'\s+')

# 阿拉伯语基础清洗：去隐形控制符/FE70孤立标符 -> NFKC -> 去 tatweel/harakat -> 数字统一 -> 空白压缩
def normalize_arabic_text(text):
    if text is None:
        text = ''
    text = str(text)
    text = _ARABIC_INVISIBLE_RE.sub('', text)
    text = _ARABIC_FE70_RE.sub('', text)
    text = unicodedata.normalize('NFKC', text)
    text = text.replace(_TATWEEL, '')
    text = _ARABIC_DIACRITICS_RE.sub('', text)
    text = text.translate(_ARABIC_DIGITS_TABLE)
    text = _WHITESPACE_RE.sub(' ', text).strip()
    return text


def normalize_arabic_for_eval(text):
    text = normalize_arabic_text(text).lower()
    text = _ARABIC_ALEF_RE.sub('\u0627', text)
    text = text.replace('\u0649', '\u064A').replace('\u0629', '\u0647')
    chars = []
    for i, ch in enumerate(text):
        if (
            ch == "'"
            and 0 < i < len(text) - 1
            and text[i - 1].isascii() and text[i - 1].isalnum()
            and text[i + 1].isascii() and text[i + 1].isalnum()
        ):
            chars.append(ch)
        elif unicodedata.category(ch).startswith('P'):
            chars.append(' ')
        else:
            chars.append(ch)
    text = ''.join(chars)
    text = _WHITESPACE_RE.sub(' ', text).strip()
    return text


def filter_nonempty_references(predictions, references):
    filtered_preds = []
    filtered_refs = []
    for pred, ref in zip(predictions, references):
        if ref is None or str(ref).strip() == '':
            continue
        filtered_preds.append(pred)
        filtered_refs.append(ref)
    return filtered_preds, filtered_refs


def quantize_timestamp(seconds: float, max_duration: float = 30.0) -> float:
    upper = max(0.0, min(float(max_duration), 30.0))
    clamped = min(max(0.0, float(seconds)), upper)
    step = int(round(clamped / 0.02 - 1e-9))
    return round(step * 0.02, 2)


def parse_whisper_timestamp_text(text: str) -> list[dict]:
    if not text or not isinstance(text, str):
        return []
    pattern = re.compile(r"<\|(\d+(?:\.\d+)?)\|>([^<>]*?)<\|(\d+(?:\.\d+)?)\|>")
    return [
        {"start": float(start), "end": float(end), "text": body}
        for start, body, end in pattern.findall(text)
    ]


def sanitize_and_quantize_segments(segments, max_duration: float = 30.0) -> list[dict]:
    if segments is None:
        return []
    if isinstance(segments, str):
        try:
            segments = json.loads(segments)
        except (ValueError, TypeError):
            return []
    if not isinstance(segments, list):
        return []

    cleaned = []
    prev_end = 0.0
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        clean_text = normalize_arabic_text(seg.get("text", ""))
        if not clean_text:
            continue
        try:
            raw_start = float(seg["start"])
            raw_end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
            continue
        adj_start = max(raw_start, prev_end)
        start_q = quantize_timestamp(adj_start, max_duration)
        end_q = quantize_timestamp(raw_end, max_duration)
        if end_q <= start_q:
            continue
        prev_end = end_q
        cleaned.append({"start": start_q, "end": end_q, "text": clean_text})
    return cleaned


def build_whisper_timestamp_text(segments, max_duration: float = 30.0) -> str:
    cleaned = sanitize_and_quantize_segments(segments, max_duration=max_duration)
    return "".join(
        f"<|{s['start']:.2f}|>{s['text']}<|{s['end']:.2f}|>" for s in cleaned
    )


def read_yaml(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

@functools.lru_cache(maxsize=1)
def parse_core_config():
    '''
    解析core/config.yaml文件，返回一个字典，包含以下键值对：
    {
        'dataset_path': [{dataset_name1:'xxxx', split:[splits,...]}, {dataset_name2:'xxxx', split2:[splits,....]}, ...],
        'model_path': model_path,
        'metrics_path': metrics_path,
        'project_path': 当前文件的parent.parent
    }
    '''
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.abspath(os.path.join(current_dir, '../core/core.yaml'))
    config_path = Path(config_path).as_posix()

    config = read_yaml(config_path)

    core_yaml_dict = {}

    dataset_paths: list = config['dataset_paths']
    for dataset_path in dataset_paths:
        if (
            'name' not in dataset_path
            or ('train_split' not in dataset_path and 'val_split' not in dataset_path)
        ):
            raise ValueError(f"core.yaml中的dataset_paths配置项必须包含name和train_split/val_split字段，当前项: {dataset_path}")
    
    project_path = Path(__file__).parent.parent
    core_yaml_dict['dataset_paths'] = dataset_paths
    core_yaml_dict['model_path'] = config['model_path']
    core_yaml_dict['metrics_path'] = config['metrics_path']
    # core_yaml_dict['project_path'] = config['project_path']
    # core_yaml_dict['data_process_path'] = os.path.join(config['project_path'], "ft_dataset_cache.ready")
    # core_yaml_dict['sign_path'] = os.path.join(config['project_path'], "sign.txt")
    core_yaml_dict['project_path'] = project_path
    core_yaml_dict['data_process_path'] = os.path.join(project_path, "ft_dataset_cache.ready")
    core_yaml_dict['sign_path'] = os.path.join(project_path, "sign.txt")
    return core_yaml_dict

'''
输出路径解释：
MODEL_PATH: 模型路径，预训练模型和微调模型的加载都使用这个路径
METRICS_PATH: metrics路径，加载wer和cer的路径
LOGGING_DIR: 日志路径，包含tensorboard日志和评估日志的父目录
MODEL_OUT_DIR: FT模型输出路径，微调模型的保存路径
MERGE_MODEL_SAVEPATH: merge模型保存路径，merge模型的保存路径
CT2_MERGE_MODEL_SAVEPATH: ct2 merge模型保存路径，ct2 merge模型的保存路径
TENSORBOARD_LOGDIR: tensorboard日志路径，tensorboard日志的保存路径
EVAL_LOGDIR: 评估日志路径，评估日志的保存路径
OFFLINE_DATA_PREPROCESS_PATH: 离线数据预处理路径，离线数据预处理后的数据保存路径
'''
@functools.lru_cache(maxsize=1)
def path_with_datesuffix(model_dir: str=None) -> dict:
    # 解析core.yaml
    config = parse_core_config()
    # 读取sign.txt文件的内容
    if model_dir == None:
        with open(config['sign_path'], 'r') as f:
            task_id = f.read()
    else:
        task_id = model_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 一级目录
    # logdir_suffix = os.path.join(os.path.join(config['project_path'], "log_dir"), task_id)
    logdir_suffix = os.path.join(config['project_path'], "log_dir")
    modelout_suffix = os.path.join(config['project_path'], "model_out")
    ft_modelout_dir = os.path.join(os.path.join(modelout_suffix, "ft_model"), task_id)
    merge_modelout_dir = os.path.join(os.path.join(modelout_suffix, "merged_model"), task_id)
    ct2_modleout_dir = os.path.join(os.path.join(modelout_suffix, "ct2_model"), task_id)
    # model_id下的目录
    # tensorboard_logdir = os.path.join(logdir_suffix, "tensor_log")
    # eval_logdir = os.path.join(logdir_suffix, "eval_log")
    tensorboard_logdir = os.path.join(os.path.join(logdir_suffix, "tensor_log"), task_id)
    eval_logdir = os.path.join(os.path.join(logdir_suffix, "eval_log"), task_id)
    offline_data_preprocess_path = os.path.join(
        os.path.join(config['project_path'], "offline_ds"), 
        f"offline_ds_{task_id}"
        )
    ft_log_path = os.path.join(logdir_suffix, "ft_log", f"ft_log_{task_id.replace('.', '_')}_{timestamp}.log")
    
    path_dict = {
         "MODEL_PATH": config['model_path'],
         "METRICS_PATH": config['metrics_path'],
         "LOGGING_DIR": logdir_suffix,
         "MODEL_OUT_DIR": ft_modelout_dir,
         "MERGE_MODEL_SAVEPATH": merge_modelout_dir,
         "CT2_MERGE_MODEL_SAVEPATH": ct2_modleout_dir,
         "TENSORBOARD_LOGDIR": tensorboard_logdir,
         "EVAL_LOGDIR": eval_logdir,
         "OFFLINE_DATA_PREPROCESS_PATH": offline_data_preprocess_path,
         "FT_LOG_PATH": ft_log_path,
         "MODEL_ID": task_id,
    }
    return path_dict


def _training_success_path(paths):
    return os.path.join(paths['MODEL_OUT_DIR'], 'training_success.json')


def validate_resume_checkpoint(paths, checkpoint_path):
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    output_dir = Path(paths['MODEL_OUT_DIR']).resolve()
    if checkpoint.parent != output_dir or not checkpoint.name.startswith('checkpoint-'):
        raise ValueError(f"续训checkpoint必须直接位于当前任务目录 {output_dir} 下: {checkpoint}")
    if not checkpoint.is_dir() or not (checkpoint / 'trainer_state.json').is_file():
        raise FileNotFoundError(f"续训checkpoint不完整，缺少trainer_state.json: {checkpoint}")
    return str(checkpoint)


def _has_adapter_weights(checkpoint):
    return any(
        (Path(checkpoint) / name).is_file()
        for name in ('adapter_model.safetensors', 'adapter_model.bin')
    )


def write_training_success(paths, final_checkpoint, best_checkpoint=None, best_eval_wer=None):
    checkpoint = Path(validate_resume_checkpoint(paths, final_checkpoint))
    if not _has_adapter_weights(checkpoint):
        raise FileNotFoundError(f"最终checkpoint缺少LoRA adapter权重: {checkpoint}")

    trainer_state = {}
    trainer_state_path = Path(final_checkpoint) / 'trainer_state.json'
    try:
        with open(trainer_state_path, 'r', encoding='utf-8') as file:
            loaded_state = json.load(file)
        if isinstance(loaded_state, dict):
            trainer_state = loaded_state
    except (OSError, ValueError):
        pass

    if best_checkpoint is None:
        best_checkpoint = trainer_state.get('best_model_checkpoint')
    resolved_best_checkpoint = str(checkpoint)
    if best_checkpoint is not None:
        try:
            candidate = validate_resume_checkpoint(paths, best_checkpoint)
            if _has_adapter_weights(candidate):
                resolved_best_checkpoint = candidate
        except (ValueError, FileNotFoundError, TypeError, OSError):
            pass

    if best_eval_wer is None:
        best_eval_wer = trainer_state.get('best_metric')

    state = {
        'model_id': paths['MODEL_ID'],
        'final_checkpoint': str(checkpoint),
        'best_checkpoint': resolved_best_checkpoint,
        'best_eval_wer': float(best_eval_wer) if best_eval_wer is not None else None,
    }
    state_path = _training_success_path(paths)
    temp_path = f'{state_path}.tmp'
    with open(temp_path, 'w', encoding='utf-8') as file:
        json.dump(state, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, state_path)
    return state


def read_training_success(paths):
    with open(_training_success_path(paths), 'r', encoding='utf-8') as file:
        state = json.load(file)
    if state.get('model_id') != paths['MODEL_ID']:
        raise ValueError('训练成功状态中的model_id与当前任务不一致')
    checkpoint = validate_resume_checkpoint(paths, state['final_checkpoint'])
    if not _has_adapter_weights(checkpoint):
        raise FileNotFoundError(f"最终checkpoint缺少LoRA adapter权重: {checkpoint}")
    state['final_checkpoint'] = checkpoint

    if state.get('best_checkpoint') is None:
        state['best_checkpoint'] = checkpoint
    else:
        best_checkpoint = validate_resume_checkpoint(paths, state['best_checkpoint'])
        if not _has_adapter_weights(best_checkpoint):
            raise FileNotFoundError(f"最优checkpoint缺少LoRA adapter权重: {best_checkpoint}")
        state['best_checkpoint'] = best_checkpoint
    state.setdefault('best_eval_wer', None)
    return state


def valid_tool_config(config_path):
    '''
    检查tools/tool.yaml的配置项是否合法
    1. 文件必须存在
    2. 配置项必须包含change_audio2array
    3. 配置项change_audio2array必须包含data_rootpath
    4. 配置项change_audio2array中包含的语种必须在SUPPORT_LAUNGUAGE之中
    '''
    # 检查文件是否存在
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"{config_path} 不存在，请检查环境")
    # 检查值是否合法
    config = read_yaml(config_path)
    if not 'change_audio2array' in config.keys():
        raise ValueError("tools/tool.yaml的配置项必须包含change_audio2array")
    # 检查是否包含data_rootpath
    if 'data_rootpath' not in config['change_audio2array'].keys():
        raise ValueError("tools/tool.yaml的配置项change_audio2array必须包含data_rootpath")
    # 检查是否是支持的语种
    config_laungs = [laung for laung in config['change_audio2array'].keys() if laung != 'data_rootpath' and laung in SUPPORT_LAUNGUAGES]
    if len(config_laungs) == 0:
        raise ValueError(f"tools/tool.yaml的配置项change_audio2array中必须包含语种文件夹 {SUPPORT_LAUNGUAGES}")

    for laung in config['change_audio2array'].keys():
        if laung == 'data_rootpath':
            continue
        if laung not in SUPPORT_LAUNGUAGES:
            raise ValueError(f"tools/tool.yaml的配置项change_audio2array中包含不支持的语种文件夹: {laung}")
        
def format_print(file_name, content):
    print(f"{file_name}: {content}")

def log_docker_compose(logger):
    compose_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'docker-compose.yaml',
    )
    with open(compose_path, 'r', encoding='utf-8') as compose_file:
        compose_text = compose_file.read()
    logger.info(
        "DOCKER_COMPOSE_YAML_ORIGINAL_BEGIN path=%s\n%s\nDOCKER_COMPOSE_YAML_ORIGINAL_END",
        compose_path,
        compose_text,
    )