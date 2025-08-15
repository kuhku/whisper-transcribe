"""
デバイス自動判定とデバイス固有設定管理
"""
import os
import sys
from typing import Optional, Dict, Any
import torch


def _setup_mps_environment() -> None:
    """MPS用の環境変数を設定"""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _is_mps_available() -> bool:
    """MPS利用可能かチェック"""
    try:
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except Exception:
        return False


def pick_device(user_choice: str = "auto") -> str:
    """
    利用可能なデバイスを自動選択
    
    Args:
        user_choice: "auto" | "cuda" | "mps" | "cpu"
    
    Returns:
        選択されたデバイス名
    
    優先順位: CUDA → CPU （MPSは互換性問題のため一時的に無効）
    """
    if user_choice != "auto":
        if user_choice == "mps":
            print("[warning] MPS support is temporarily disabled due to PyTorch 2.8.0 compatibility issues.", file=sys.stderr)
            print("[warning] Using CPU instead. This will be fixed in future PyTorch releases.", file=sys.stderr)
            return "cpu"
        return user_choice
    
    if torch.cuda.is_available():
        return "cuda"
    
    # MPS is temporarily disabled due to SparseMPS backend issues in PyTorch 2.8.0
    # This affects M1/M2/M3/M4 Macs. Will be re-enabled when PyTorch fixes the issue.
    # Tracking issue: https://github.com/pytorch/pytorch/issues
    # if _is_mps_available():
    #     _setup_mps_environment()
    #     return "mps"
    
    return "cpu"


def get_device_config(device: str, threads: Optional[int] = None) -> Dict[str, Any]:
    """
    デバイスに応じた最適化設定を返す
    
    Args:
        device: デバイス名
        threads: CPUスレッド数（CPUの場合のみ有効）
    
    Returns:
        デバイス固有の設定辞書
    """
    config: Dict[str, Any] = {
        "fp16": device == "cuda"  # CUDAのみfp16有効、MPSではFalse
    }
    
    if device == "cpu" and threads is not None:
        config["threads"] = threads
        torch.set_num_threads(threads)
    
    return config