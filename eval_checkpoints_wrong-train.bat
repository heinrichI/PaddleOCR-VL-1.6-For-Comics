@echo off
set TRANSFORMERS_NO_TF=1
set TF_ENABLE_ONEDNN_OPTS=0
c:\Python310\python.exe -X faulthandler -u eval_checkpoints_wrong.py "j:\Comic translate\PaddleOCR-VL-For-Manga\data\train" ocr
pause
