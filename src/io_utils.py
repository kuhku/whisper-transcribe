"""
入出力処理ユーティリティ
ファイル検証、形式判定、出力処理を担当
"""
import sys
import shutil
from pathlib import Path
from typing import Optional, Set


# サポートする音声ファイル形式
SUPPORTED_AUDIO_EXTENSIONS: Set[str] = {
    ".m4a", ".mp4", ".wav", ".mp3", ".caf", 
    ".aac", ".flac", ".ogg", ".opus", ".webm"
}

# サポートする出力形式
SUPPORTED_OUTPUT_FORMATS: Set[str] = {"txt", "srt", "vtt"}


class AudioFileError(Exception):
    """音声ファイル関連のエラー"""
    pass


def validate_input_file(input_path: Path) -> bool:
    """
    入力音声ファイルの検証
    
    Args:
        input_path: 入力ファイルパス
    
    Returns:
        検証成功時True
    
    Raises:
        FileNotFoundError: ファイルが存在しない
        AudioFileError: サポートされない形式
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if not input_path.is_file():
        raise AudioFileError(f"Path is not a file: {input_path}")
    
    extension = input_path.suffix.lower()
    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise AudioFileError(
            f"Unsupported audio format: {extension}\n"
            f"Supported formats: {supported_list}"
        )
    
    return True


def infer_output_format(
    output_path: Optional[Path], 
    explicit_format: Optional[str]
) -> str:
    """
    出力形式を推論
    
    Args:
        output_path: 出力ファイルパス（オプション）
        explicit_format: 明示的な形式指定（オプション）
    
    Returns:
        出力形式（txt/srt/vtt）
    """
    # 明示的な指定を最優先
    if explicit_format and explicit_format in SUPPORTED_OUTPUT_FORMATS:
        return explicit_format
    
    # ファイルパスの拡張子から推論
    if output_path and output_path.suffix:
        ext = output_path.suffix.lower().lstrip(".")
        if ext in SUPPORTED_OUTPUT_FORMATS:
            return ext
    
    # デフォルトはテキスト形式
    return "txt"


def determine_output_path(output: Optional[str], format: str) -> Optional[Path]:
    """
    出力パスを決定（拡張子の自動付与含む）
    
    Args:
        output: 出力パス文字列（オプション）
        format: 出力形式
    
    Returns:
        決定された出力パス、またはNone（標準出力の場合）
    """
    if not output:
        return None
    
    output_path = Path(output).expanduser().resolve()
    
    # 適切な拡張子を確保
    if not output_path.suffix or output_path.suffix.lower().lstrip(".") not in SUPPORTED_OUTPUT_FORMATS:
        output_path = output_path.with_suffix(f".{format}")
    
    return output_path


def save_text_output(text: str, output_path: Optional[Path]) -> None:
    """
    テキストを出力（ファイルまたは標準出力）
    
    Args:
        text: 出力するテキスト
        output_path: 出力先ファイルパス（Noneの場合は標準出力）
    """
    formatted_text = text.strip() + "\n"
    
    if output_path:
        # ディレクトリを作成
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # UTF-8でファイルに書き込み
        output_path.write_text(formatted_text, encoding="utf-8")
    else:
        # 標準出力に出力
        sys.stdout.write(formatted_text)
        sys.stdout.flush()


def check_ffmpeg_available() -> bool:
    """
    ffmpegコマンドの利用可能性をチェック
    
    Returns:
        ffmpegが利用可能な場合True
    """
    return shutil.which("ffmpeg") is not None