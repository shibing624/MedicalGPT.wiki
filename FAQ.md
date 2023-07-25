1. 问：报错"NotImplementedError: Cannot copy out of meta tensor; no data!"

答：单卡显存不足，device_map='auto'在gpu占满下，会自动利用cpu加载模型，导致`_move_model_to_device`错误。
解决方法：指定多卡训练即可，参考`CUDA_VISIBLE_DEVICES=0,1,2 python supervised_finetuning.py ...`
