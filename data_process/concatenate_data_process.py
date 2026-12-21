from api.data_process import data_process
from datasets import load_from_disk, concatenate_datasets, DatasetDict, Audio
from util.utils import parse_core_config

'''
合并core.yaml中的多个dataset_paths
'''
class concatenate_data_process(data_process):
    def fetch_data(self) -> DatasetDict:
        '''
        获取util.common.py中的DATASET_PATH
        并加载train到数据
        '''
        config = parse_core_config()
        dataset_paths = config['dataset_paths']

        train_datasets_list = []
        val_dataseets_list = []
        for dataset_path in dataset_paths:
            path = dataset_path['name']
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
                    ds = (ds.cast_column("audio", Audio(sampling_rate=16000))
                        .select_columns(['audio', 'sentence', 'locale']))
                    train_datasets_list.append(ds)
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
                    ds = (ds.cast_column("audio", Audio(sampling_rate=16000))
                          .select_columns(['audio', 'sentence', 'locale']))
                    val_dataseets_list.append(ds)


        common_voice = DatasetDict()
        if not train_datasets_list:
            raise ValueError(f"core.yaml中的dataset_paths配置项必须包含train_split字段，当前项: {dataset_path}")
        if not val_dataseets_list:
            raise ValueError(f"core.yaml中的dataset_paths配置项必须包含val_split字段，当前项: {dataset_path}")
        common_voice['train'] = concatenate_datasets(train_datasets_list)
        common_voice['validation'] = concatenate_datasets(val_dataseets_list)
        print(common_voice)
        return common_voice
