"""Настройки API локальной модели с поддержкой вызова функций."""
import os
MODEL = os.getenv('IBYM_MODEL', 'ibym-qwen4')
LABEL = {'ibym-qwen4':'Qwen4 35B-A3B','qwen3-14b':'Qwen3 14B'}.get(MODEL,MODEL)
URL = os.getenv('IBYM_BASE_URL','http://127.0.0.1:8784/v1').rstrip('/')
