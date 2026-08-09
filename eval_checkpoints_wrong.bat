@echo off
set TRANSFORMERS_NO_TF=1
set TF_ENABLE_ONEDNN_OPTS=0
set EVAL_DATA_PATH=j:\Comic translate\PaddleOCR-VL-For-Manga\data\train
c:\Python310\python.exe -X faulthandler -u eval_checkpoints_wrong.py "%EVAL_DATA_PATH%"
pause
