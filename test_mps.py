#!/usr/bin/env python3
"""
MPS動作テストスクリプト
"""
import torch
import whisper

print(f"PyTorch version: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")

# 環境変数を設定
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

try:
    print("\nTrying to load Whisper model on MPS...")
    # fp16をFalseにしてMPSで読み込み
    model = whisper.load_model("tiny", device="mps")
    print("✅ Model loaded successfully on MPS!")
    
    # ダミーの音声データでテスト
    print("\nTesting inference...")
    audio = whisper.pad_or_trim(torch.zeros(16000 * 30))
    
    # fp16=Falseで推論
    result = model.transcribe(audio, fp16=False)
    print("✅ Inference successful on MPS!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nTrying CPU fallback...")
    model = whisper.load_model("tiny", device="cpu")
    print("✅ Model loaded on CPU")