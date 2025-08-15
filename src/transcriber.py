"""
Whisperモデルラッパー
モデル管理と文字起こし処理を担当
"""
import sys
from dataclasses import dataclass
from typing import Optional, Dict, Any
import whisper
from whisper.utils import get_writer


@dataclass
class TranscriptionOptions:
    """
    文字起こしオプション設定
    """
    language: str = "auto"  # 言語設定（"auto", "ja", "en"など）
    task: str = "transcribe"  # タスク（"transcribe" or "translate"）
    temperature: float = 0.0  # サンプリング温度（0.0で決定的）
    condition_on_previous_text: bool = True  # 前のテキストを考慮
    initial_prompt: Optional[str] = None  # 初期プロンプト（書式誘導用）
    no_timestamps: bool = False  # タイムスタンプ抑制（txt出力用）


class WhisperTranscriber:
    """
    Whisperモデルのラッパークラス
    """
    
    @staticmethod
    def _get_model_size(model_name: str) -> Optional[str]:
        """モデルサイズの目安を返す"""
        sizes = {
            "tiny": "39 MB",
            "tiny.en": "39 MB",
            "base": "74 MB",
            "base.en": "74 MB",
            "small": "244 MB",
            "small.en": "244 MB",
            "medium": "769 MB",
            "medium.en": "769 MB",
            "large": "1550 MB",
            "large-v1": "1550 MB",
            "large-v2": "1550 MB",
            "large-v3": "1550 MB",
        }
        return sizes.get(model_name)
    
    def __init__(
        self, 
        model_name: str, 
        device: str, 
        fp16: bool = False,
        verbose_loading: bool = False
    ):
        """
        Args:
            model_name: モデル名（small, medium, large等）
            device: デバイス（cpu, cuda, mps）
            fp16: 半精度演算の使用
            verbose_loading: モデル読み込み時の詳細表示
        """
        self.model_name = model_name
        self.device = device
        self.fp16 = fp16
        
        if verbose_loading:
            print(f"[info] Loading model '{model_name}' on {device}...", file=sys.stderr)
            model_size = self._get_model_size(model_name)
            if model_size:
                print(f"[info] Model size: ~{model_size} (will be downloaded on first use)", file=sys.stderr)
        
        try:
            self.model = whisper.load_model(model_name, device=device)
        except RuntimeError as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg:
                raise RuntimeError(
                    f"Out of memory loading model '{model_name}' on {device}. "
                    f"Try a smaller model (small/medium) or use CPU device."
                )
            elif device == "mps" and ("not implemented" in error_msg or "sparsemps" in error_msg):
                print(f"[warning] MPS operation failed, falling back to CPU", file=sys.stderr)
                self.device = "cpu"
                self.fp16 = False
                self.model = whisper.load_model(model_name, device="cpu")
            else:
                raise RuntimeError(f"Failed to load model '{model_name}': {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model '{model_name}': {e}")
        
        if verbose_loading:
            print(f"[info] Model loaded successfully", file=sys.stderr)
    
    def transcribe(
        self, 
        audio_path: str, 
        options: TranscriptionOptions,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        音声ファイルを文字起こし
        
        Args:
            audio_path: 音声ファイルパス
            options: 文字起こしオプション
            verbose: 詳細出力
        
        Returns:
            文字起こし結果の辞書
        """
        # 基本パラメータ
        transcribe_kwargs = {
            "task": options.task,
            "temperature": options.temperature,
            "condition_on_previous_text": options.condition_on_previous_text,
            "verbose": verbose,
            "fp16": self.fp16
        }
        
        # 言語設定（autoの場合は指定しない）
        if options.language != "auto":
            transcribe_kwargs["language"] = options.language
        
        # 初期プロンプト（句読点や書式の誘導）
        if options.initial_prompt:
            transcribe_kwargs["initial_prompt"] = options.initial_prompt
        
        if verbose:
            print(f"[info] Transcribing: {audio_path}", file=sys.stderr)
        
        try:
            result = self.model.transcribe(audio_path, **transcribe_kwargs)
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {e}")
        
        if verbose:
            detected_lang = result.get("language", "unknown")
            print(f"[info] Detected language: {detected_lang}", file=sys.stderr)
        
        return result


def format_result(result: Dict[str, Any], format: str) -> str:
    """
    結果をテキスト形式にフォーマット
    
    Args:
        result: Whisperの結果辞書
        format: 出力形式（txt/srt/vtt）
    
    Returns:
        フォーマット済みテキスト
    """
    if format == "txt":
        # プレーンテキスト出力
        return result.get("text", "").strip()
    
    # SRT/VTT形式は別途writer APIを使用するため、ここでは処理しない
    return result.get("text", "").strip()


def save_subtitle(
    result: Dict[str, Any],
    output_path: str,
    format: str,
    verbose: bool = False
) -> None:
    """
    字幕形式（SRT/VTT）で保存
    
    Args:
        result: Whisperの結果辞書
        output_path: 出力ファイルパス
        format: 字幕形式（srt/vtt）
        verbose: 詳細出力
    """
    if format not in {"srt", "vtt"}:
        raise ValueError(f"Unsupported subtitle format: {format}")
    
    writer = get_writer(format, str(output_path))
    writer(result, output_path)
    
    if verbose:
        print(f"[info] Saved {format.upper()} to: {output_path}", file=sys.stderr)