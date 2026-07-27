@echo off
set TRANSFORMERS_NO_TF=1
set TF_ENABLE_ONEDNN_OPTS=0
set MODEL_PATH=j:/Comic translate/PaddleOCR-VL-1.6-For-Comics/output/best_model
c:\Python310\python.exe eval_cer_wer.py "j:\Comic translate\PaddleOCR-VL-For-Manga\data\train" ocr
pause
