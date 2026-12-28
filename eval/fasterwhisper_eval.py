#!/usr/bin/python
# -*- coding: utf-8 -*-
from datasets import load_dataset, load_from_disk
from tqdm import tqdm
from faster_whisper import WhisperModel, BatchedInferencePipeline
from multiprocessing import Pool
import multiprocessing as mp
from util.utils import *
import time
import numpy as np
from collections import deque
from concurrent.futures import ProcessPoolExecutor,as_completed

_current_file_name = os.path.basename(__file__)

# 每处理多少条样本输出一次进度
PROGRESS_INTERVAL = 100


class _LazyEvaluateLoader:
    @staticmethod
    def load(*args, **kwargs):
        import evaluate
        return evaluate.load(*args, **kwargs)


evaluate = _LazyEvaluateLoader()


def _safe_compute_metric(metric, predictions, references):
    preds, refs = filter_nonempty_references(predictions, references)
    if not refs:
        return 0.0
    return metric.compute(predictions=preds, references=refs)


'''
微调后生成的faster-whisper模型
用于评估训练后模型的错误率
'''
def process_checkpoint(gpu_id: int, checkpoint_dir, paths: dict, log_file: str, eval_config, model_id: str):
    # print(f'接收到的gpu {gpu_id}, checkpoint dir: {checkpoint_dir}')
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # 限制进程到指定 GPU

    beam_size = int(eval_config.get("beam_size", 5))
    batch_size = int(eval_config.get("batch_size", 16))
    temperature = float(eval_config.get("temperature", 0.0))
    repetition_penalty = float(eval_config.get("repetition_penalty", 1.05))
    chunk_length = int(eval_config.get("chunk_length", 16))

    datapaths_eval_result = []

    if model_id == '0':
        model_path = eval_config.get("faster_whisper")
        print(f'Processing base model: gpu_id: {gpu_id}, Model path: {model_path}')
    else:
        """
        每个进程执行的函数，处理一个 checkpoint_dir
        """
        CT2_MERGE_MODEL_SAVEPATH = paths['CT2_MERGE_MODEL_SAVEPATH']
        model_path = os.path.join(CT2_MERGE_MODEL_SAVEPATH, checkpoint_dir)
        
    # 加载模型，使用batched_model进行推理
    model = WhisperModel(
        model_path,
        compute_type='int8_float16',
        num_workers=4,
        device='cuda',
        local_files_only=True)
    print(f"{_current_file_name}: Processing ft model \n gpu_id: {gpu_id}, checkpoint_dir: {checkpoint_dir}, \
          Model path {model_path},ct2 model device {model.model.device}, CT2 model compute type:{model.model.compute_type}", flush=True)
    batched_model = BatchedInferencePipeline(model=model)

    array_data_paths = eval_config.get("array_data_path")
    for data_config in array_data_paths:
        data_path = data_config.get("path")
        data_split = data_config.get("split")

        # 获取eval.yaml中array_data_path的值
        test_ds = load_from_disk(data_path)[data_split]

        # 存储预测结果和实际结果，用于cer计算
        predictions_eval_norm = []
        references_eval_norm = []
        predictions_remove_ad = []
        references_remove_ad = []
        predictions_with_ad = []
        references_with_ad = []
        
        error_times = 0
        total = len(test_ds)
        # 逐个推理
        for step, sample in enumerate(tqdm(test_ds)):
            # 容器内无 TTY 时进度条不便查看，按固定步数输出一行进度并立即刷出
            if step % PROGRESS_INTERVAL == 0:
                print(f'进度: gpu {gpu_id}, model {checkpoint_dir or "base"}, {step}/{total}', flush=True)

            audio = sample['audio']['array'].astype(np.float32)
            try:
                if 'locale' in sample.keys():
                    language = sample['locale'] if sample['locale'] is not None else None
                else:
                    language = None

                segments, info = batched_model.transcribe(
                    audio = audio,
                    language=language,
                    beam_size=beam_size,
                    batch_size=batch_size,
                    word_timestamps=True,
                    vad_filter=True,
                    temperature=temperature,
                    chunk_length=chunk_length,
                    repetition_penalty=repetition_penalty,
                )
                prediction_with_ad = "".join(segment.text for segment in segments)
                reference_with_ad = sample['sentence']
                prediction_eval_norm = normalize_arabic_for_eval(prediction_with_ad)
                reference_eval_norm = normalize_arabic_for_eval(reference_with_ad)
                prediction_remove_ad = normalize_arabic_text(prediction_with_ad)
                reference_remove_ad = normalize_arabic_text(reference_with_ad)

                predictions_eval_norm.append(prediction_eval_norm)
                references_eval_norm.append(reference_eval_norm)
                predictions_remove_ad.append(prediction_remove_ad)
                references_remove_ad.append(reference_remove_ad)
                predictions_with_ad.append(prediction_with_ad)
                references_with_ad.append(reference_with_ad)
            except Exception as e:
                error_times += 1
        print(f'进度: gpu {gpu_id}, model {checkpoint_dir or "base"}, {total}/{total} 完成, error_times: {error_times}', flush=True)

        # 测评
        metric_wer = evaluate.load(os.path.join(paths['METRICS_PATH'], "wer"))
        metric_cer = evaluate.load(os.path.join(paths['METRICS_PATH'], "cer"))
        wer_eval_norm = _safe_compute_metric(metric_wer, predictions_eval_norm, references_eval_norm)
        cer_eval_norm = _safe_compute_metric(metric_cer, predictions_eval_norm, references_eval_norm)
        wer_remove_ad = _safe_compute_metric(metric_wer, predictions_remove_ad, references_remove_ad)
        cer_remove_ad = _safe_compute_metric(metric_cer, predictions_remove_ad, references_remove_ad)
        wer_with_ad = _safe_compute_metric(metric_wer, predictions_with_ad, references_with_ad)
        cer_with_ad = _safe_compute_metric(metric_cer, predictions_with_ad, references_with_ad)

        output_info = f'DataPath: {data_path}, Split: {data_split}, Model {checkpoint_dir} -- WER标准归一化: {wer_eval_norm}, CER标准归一化: {cer_eval_norm} -- WER去标符: {wer_remove_ad}, CER去标符: {cer_remove_ad} -- WER带标符: {wer_with_ad}, CER带标符: {cer_with_ad}'
        print(output_info)
        with open(log_file, "a") as f:
            f.write(output_info + '\n') 
        datapaths_eval_result.append(output_info)

    return datapaths_eval_result

def main(model_id=None):
    mp.set_start_method("spawn", force=True)
    print(f'model_id: {model_id}')
    # 开始执行时间
    start_time = time.time()
    # 查看eval.yaml文件是否存在
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, 'eval.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"eval.yaml不存在：{config_path}")

    # 读取eval.yaml文件
    eval_config = read_yaml(config_path)
    num_process_pergpu = eval_config.get("num_process_pergpu")  # 每个gpu上可以执行的进程数量： num_process_pergpu: 4
    gpus = eval_config.get("gpus").split(',')  #可用gpu的id，例如 gpus: "1,2,3,4"
    gpu_count = len(gpus)

    # 取转换后的模型地址
    paths: dict = path_with_datesuffix(model_id)
    CT2_MERGE_MODEL_SAVEPATH = paths['CT2_MERGE_MODEL_SAVEPATH']
    # 获取日志文件夹，如果不存在就创建一个
    eval_logdir = paths['EVAL_LOGDIR']
    if not os.path.exists(eval_logdir):
        os.makedirs(eval_logdir)
    # 获取日志文件，如果存在就删除
    log_file = os.path.join(eval_logdir, f"asr_cp_{model_id}_array.txt")
    if os.path.exists(log_file) and os.path.isfile(log_file):
        print(f'{__file__}：日志存在，已删除 {log_file}')
        os.remove(log_file)
    # 获取所有的 checkpoint_dir
    if model_id == '0':
        tasks = [('', paths, log_file, eval_config, model_id)]
    else:
        tasks = [(checkpoint_dir, paths, log_file, eval_config, model_id) for checkpoint_dir in os.listdir(CT2_MERGE_MODEL_SAVEPATH)]

    gpu_queues = {gpu_id: deque() for gpu_id in gpus}
    for i, task in enumerate(tasks):
        gpu_id = gpus[i % gpu_count]
        gpu_queues[gpu_id].append((gpu_id, *task))

    results = []
    executors = {}
    futures = []

    for gpu, task_list in gpu_queues.items():
        # os.environ["CUDA_VISIBLE_DEVICES"]是主进程上设置，子进程会直接复制主进程的设置
        # 例如此处os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)，
        # gpu=1时，创建出的ProcessPoolExecutor会直接复制 主进程gpu=1的配置
        # gpu=2时，创建出的ProcessPoolExecutor会直接复制 主进程gpu=2的配置
        # 从而达到 将不同的task分配到不同gpu上的任务
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        executor = ProcessPoolExecutor(
            max_workers=num_process_pergpu
            )
        executors[gpu] = executor
        for args in task_list:
            future = executor.submit(process_checkpoint, *args)
            futures.append(future)
    
    for f in as_completed(futures):
        results.append(f.result())

    for ex in executors.values():
        ex.shutdown()

    # 打印所有线程返回结果
    print("\n".join(s for each_checkpoint_rsts in results for s in each_checkpoint_rsts))

    # 计算所有线程返回结果的平均值
    # total_remove_wer = sum(result[0] for result in results) / len(results)
    # total_remove_cer = sum(result[1] for result in results) / len(results)
    # total_wer_ad = sum(result[2] for result in results) / len(results)
    # total_cer_ad = sum(result[3] for result in results) / len(results)

    # print(f"平均的 WER去标符: {total_remove_wer} 平均的 CER去标符: {total_remove_cer} 平均的 WER带标符: {total_wer_ad} 平均的 CER带标符: {total_cer_ad}")
    # with open(log_file, "a") as f:
    #     f.write(f"平均的 WER去标符: {total_remove_wer} 平均的 CER去标符: {total_remove_cer} 平均的 WER带标符: {total_wer_ad} 平均的 CER带标符: {total_cer_ad}\n")
    print(f'日志已保存到: {log_file}')
    # 结束执行时间
    end_time = time.time()
    print(f"执行时间: {end_time - start_time}秒")

if __name__ == "__main__":
    model_id = '0'
    main(model_id)

