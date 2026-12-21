# tools目录下存工具脚本
## 1. fasterwhisper_performance_test.py 用于faster-whisper模型的性能测试
`python fasterwhisper_performance_test.py`
## 2. audio和srt数据处理流程
该流程包含三个独立脚本
`split_longaudio_by_srt.py`   将长语音文件根据srt切割成小语音文件
`change_audio2array.py`       将上一个脚本的结果
`split_dataset.py`            将change_audio2array.py切分成train和test