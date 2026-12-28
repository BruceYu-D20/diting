import json
from api.data_process import data_process
from datasets import load_from_disk, concatenate_datasets, DatasetDict, Audio, Value
from util.utils import parse_core_config

'''
合并core.yaml中的多个dataset_paths
'''


def _has_nonempty_segments(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in ("", "[]")
    return bool(value)


def _align_split_datasets(dataset_entries):
    need_ts_columns = any(
        (use_ts is True)
        or ("has_timestamps" in ds.column_names)
        or ("segments" in ds.column_names)
        for ds, use_ts in dataset_entries
    )
    target_plain_columns = ['audio', 'sentence', 'locale']
    if not need_ts_columns:
        return [ds.select_columns(target_plain_columns) for ds, _ in dataset_entries]

    aligned = []
    for ds, use_ts in dataset_entries:
        ds_base = ds.select_columns(target_plain_columns)
        if use_ts is False:
            has_ts_col = [False] * len(ds)
            seg_col = ["[]"] * len(ds)
        else:
            if "has_timestamps" in ds.column_names:
                has_ts_col = [bool(v) for v in ds["has_timestamps"]]
            elif "segments" in ds.column_names:
                has_ts_col = [_has_nonempty_segments(v) for v in ds["segments"]]
            else:
                has_ts_col = [False] * len(ds)

            if "segments" in ds.column_names:
                raw_segments = list(ds["segments"])
            else:
                raw_segments = [None] * len(ds)
            seg_col = []
            for value in raw_segments:
                if isinstance(value, str):
                    seg_col.append(value if value.strip() else "[]")
                elif value is None:
                    seg_col.append("[]")
                else:
                    seg_col.append(json.dumps(value, ensure_ascii=False))

        aligned_ds = ds_base.add_column("has_timestamps", has_ts_col).add_column("segments", seg_col)
        for col_name, feature_type in (("has_timestamps", Value("bool")), ("segments", Value("string"))):
            casted_ds = aligned_ds.cast_column(col_name, feature_type)
            if hasattr(casted_ds, "column_names"):
                aligned_ds = casted_ds
        aligned_ds = aligned_ds.select_columns(['audio', 'sentence', 'locale', 'has_timestamps', 'segments'])
        aligned.append(aligned_ds)
    return aligned


class concatenate_data_process(data_process):
    def fetch_data(self) -> DatasetDict:
        '''
        获取util.common.py中的DATASET_PATH
        并加载train到数据
        '''
        config = parse_core_config()
        dataset_paths = config['dataset_paths']

        train_entries = []
        val_entries = []
        for dataset_path in dataset_paths:
            path = dataset_path['name']
            use_timestamps = dataset_path.get('use_timestamps')
            if 'train_split' in dataset_path and dataset_path['train_split']:
                train_splits = dataset_path['train_split']
                for split in train_splits:
                    print(f"concatenate_data_process.py: 训练集 - 正在加载数据集: {dataset_path['name']} 的 train_split: {split} ")
                    ds = load_from_disk(path)[split]
                    print(ds)
                    if 'sentence' not in ds.column_names and 'transcription' in ds.column_names:
                        ds = ds.rename_column('transcription', 'sentence')
                    if 'locale' not in ds.column_names and 'lang_id' in ds.column_names:
                        locales = ds.features['lang_id'].int2str(ds['lang_id'])
                        ds = ds.add_column('locale', [locale.split('_')[0] for locale in locales])
                    casted_ds = ds.cast_column("audio", Audio(sampling_rate=16000))
                    if hasattr(casted_ds, "column_names"):
                        ds = casted_ds
                    keep_cols = ['audio', 'sentence', 'locale'] + [
                        col for col in ('has_timestamps', 'segments') if col in ds.column_names
                    ]
                    ds = ds.select_columns(keep_cols)
                    train_entries.append((ds, use_timestamps))
            # 如果val_split 不为空
            if 'val_split' in dataset_path and dataset_path['val_split']:
                val_splits = dataset_path['val_split']
                for split in val_splits:
                    print(f"concatenate_data_process.py: 验证集 - 正在加载数据集: {dataset_path['name']} 的 val_split: {split} ")
                    ds = load_from_disk(path)[split]
                    if 'sentence' not in ds.column_names and 'transcription' in ds.column_names:
                        ds = ds.rename_column('transcription', 'sentence')
                    if 'locale' not in ds.column_names and 'lang_id' in ds.column_names:
                        locales = ds.features['lang_id'].int2str(ds['lang_id'])
                        ds = ds.add_column('locale', [locale.split('_')[0] for locale in locales])
                    casted_ds = ds.cast_column("audio", Audio(sampling_rate=16000))
                    if hasattr(casted_ds, "column_names"):
                        ds = casted_ds
                    keep_cols = ['audio', 'sentence', 'locale'] + [
                        col for col in ('has_timestamps', 'segments') if col in ds.column_names
                    ]
                    ds = ds.select_columns(keep_cols)
                    val_entries.append((ds, use_timestamps))

        if not train_entries:
            raise ValueError(f"core.yaml中的dataset_paths配置项必须包含train_split字段，当前项: {dataset_path}")
        if not val_entries:
            raise ValueError(f"core.yaml中的dataset_paths配置项必须包含val_split字段，当前项: {dataset_path}")

        train_datasets_list = _align_split_datasets(train_entries)
        val_datasets_list = _align_split_datasets(val_entries)
        common_voice = DatasetDict()
        common_voice['train'] = concatenate_datasets(train_datasets_list)
        common_voice['validation'] = concatenate_datasets(val_datasets_list)
        print(common_voice)
        return common_voice
