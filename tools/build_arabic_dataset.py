from pathlib import Path

from datasets import DatasetDict, concatenate_datasets, load_from_disk


DATASET_PATHS = [
    "/data1/asr_datasets/asr-egarbcsc-split",
    "/data1/asr_datasets/Casablanca",
    "/data1/asr_datasets/common_voice_21",
    "/data1/asr_datasets/customer_0817_split",
    "/data1/asr_datasets/egyptian-mgb3-split",
    "/data1/asr_datasets/fleurs-split",
    "/data1/asr_datasets/wanjuan_ar-split",
]
OUTPUT_PATH = "/data1/asr_datasets/arabic_dataset"
COLUMNS = ["audio", "sentence", "locale"]
SEED = 42


def main():
    if Path(OUTPUT_PATH).exists():
        raise FileExistsError(f"输出目录已存在，为避免覆盖已停止: {OUTPUT_PATH}")

    split_parts = {"train": [], "test": [], "validation": []}
    for dataset_path in DATASET_PATHS:
        dataset = load_from_disk(dataset_path)
        for split_name, split in dataset.items():
            if split_name in split_parts:
                split_parts[split_name].append(split.select_columns(COLUMNS))

    sampled_splits = {}
    for split_name, parts in split_parts.items():
        if not parts:
            continue

        combined = concatenate_datasets(parts)
        sample_count = combined.num_rows // 2
        sampled = combined.shuffle(seed=SEED).select(range(sample_count))
        sampled_splits[split_name] = sampled
        print(f"{split_name}: {combined.num_rows} -> {sampled.num_rows}")

    result = DatasetDict(sampled_splits)
    result.save_to_disk(OUTPUT_PATH)
    print(f"已保存到 {OUTPUT_PATH}")
    print(result)


if __name__ == "__main__":
    main()
