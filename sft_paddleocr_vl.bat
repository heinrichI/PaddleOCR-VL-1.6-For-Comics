@echo off
set TRANSFORMERS_NO_TF=1
set TF_ENABLE_ONEDNN_OPTS=0
c:\Python310\python.exe -X faulthandler -u sft_paddleocr_vl.py --output_dir ./output --num_train_epochs 16 --logging_steps 1 --report_to none
pause
