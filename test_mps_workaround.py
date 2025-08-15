#!/usr/bin/env python3
"""
MPS回避策テスト - モデルをCPUで読み込んでからMPSに移動
"""
import torch
import whisper
import warnings

print(f"PyTorch version: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")

# 環境変数を設定
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

try:
    print("\n方法1: CPUで読み込んでからMPSに移動...")
    
    # まずCPUで読み込む
    model = whisper.load_model("tiny", device="cpu")
    print("✅ Model loaded on CPU")
    
    # MPSに移動を試みる
    print("Moving model to MPS...")
    model = model.to("mps")
    print("✅ Model moved to MPS!")
    
    # ダミーの音声データでテスト
    print("\nTesting inference on MPS...")
    audio = whisper.pad_or_trim(torch.zeros(16000 * 30))
    
    # MPSで推論（fp16=False）
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.transcribe(audio, fp16=False)
    
    print("✅ Inference successful on MPS!")
    print(f"Result text: '{result['text']}'")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nThis approach doesn't work either. CPU is the only stable option for now.")