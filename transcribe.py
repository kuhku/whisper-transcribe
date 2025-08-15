#!/usr/bin/env python3
"""
Whisper Transcribe CLI
音声ファイルをテキストに変換するCLIツール
"""
import argparse
import os
import sys
from pathlib import Path

from src.device import pick_device, get_device_config
from src.io_utils import (
    validate_input_file,
    infer_output_format,
    determine_output_path,
    save_text_output,
    check_ffmpeg_available
)
from src.transcriber import (
    WhisperTranscriber,
    TranscriptionOptions,
    format_result,
    save_subtitle
)


def parse_arguments():
    """コマンドライン引数の解析"""
    parser = argparse.ArgumentParser(
        description="Whisper transcription CLI for Japanese and English audio files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (output to stdout)
  %(prog)s voice.m4a
  
  # Save to file with language specification
  %(prog)s voice.m4a -o transcript.txt --language ja
  
  # Generate subtitles
  %(prog)s voice.m4a --format srt -o subtitles.srt
  
  # Use large model with GPU/MPS
  %(prog)s voice.m4a --model large --language ja
        """
    )
    
    # 位置引数
    parser.add_argument(
        "input",
        help="Path to audio file (m4a/mp4/wav/mp3/caf/aac etc.)"
    )
    
    # 出力オプション
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: stdout for txt format)"
    )
    parser.add_argument(
        "--format",
        choices=["txt", "srt", "vtt"],
        help="Output format (default: inferred from extension or txt)"
    )
    
    # モデル設定
    parser.add_argument(
        "--model",
        default="medium",
        help="Whisper model name (tiny/base/small/medium/large, default: medium)"
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Language code (auto/ja/en etc., default: auto, recommend 'ja' for Japanese)"
    )
    
    # タスク設定
    parser.add_argument(
        "--task",
        choices=["transcribe", "translate"],
        default="transcribe",
        help="Task type (transcribe: keep original language, translate: to English)"
    )
    
    # デバイス設定
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device to use (default: auto-detect CUDA→MPS→CPU)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="Number of CPU threads (only for CPU device)"
    )
    
    # 詳細オプション
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Suppress timestamps in output (txt format only)"
    )
    parser.add_argument(
        "--initial-prompt",
        help="Initial prompt for style/terminology guidance (e.g., '句読点は、。を使用')"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show progress and model loading information"
    )
    
    return parser.parse_args()


def main():
    """メイン処理"""
    args = parse_arguments()
    
    # 入力ファイルの検証
    input_path = Path(args.input).expanduser().resolve()
    try:
        validate_input_file(input_path)
    except (FileNotFoundError, Exception) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    
    # ffmpegの確認（必須）
    if not check_ffmpeg_available():
        print(
            "Error: ffmpeg is required but not found in PATH.\n"
            "Please install ffmpeg:\n"
            "  macOS:  brew install ffmpeg\n"
            "  Ubuntu: sudo apt install ffmpeg\n"
            "  Windows: choco install ffmpeg or download from ffmpeg.org",
            file=sys.stderr
        )
        sys.exit(1)
    
    # 出力設定
    output_format = infer_output_format(
        Path(args.output) if args.output else None,
        args.format
    )
    output_path = determine_output_path(args.output, output_format)
    
    # デバイス設定
    device = pick_device(args.device)
    device_config = get_device_config(device, args.threads)
    
    if args.verbose:
        print(f"[info] Using device: {device}", file=sys.stderr)
        if device == "cpu" and args.threads:
            print(f"[info] CPU threads: {args.threads}", file=sys.stderr)
    
    # モデル読み込みと文字起こし
    try:
        # Whisperトランスクライバーの初期化
        transcriber = WhisperTranscriber(
            model_name=args.model,
            device=device,
            fp16=device_config["fp16"],
            verbose_loading=args.verbose
        )
        
        # 文字起こしオプション
        options = TranscriptionOptions(
            language=args.language,
            task=args.task,
            initial_prompt=args.initial_prompt,
            no_timestamps=args.no_timestamps
        )
        
        # 文字起こし実行
        if args.verbose:
            print(f"[info] Processing: {input_path.name}", file=sys.stderr)
        
        result = transcriber.transcribe(
            str(input_path),
            options,
            verbose=args.verbose
        )
        
        # 結果の出力
        if output_format in ["srt", "vtt"]:
            # 字幕形式で保存
            if not output_path:
                # 標準出力には対応しない
                output_path = input_path.with_suffix(f".{output_format}")
            
            from whisper.utils import get_writer
            output_dir = output_path.parent
            writer = get_writer(output_format, str(output_dir))
            writer(result, str(input_path))
            
            # 出力ファイル名が異なる場合はリネーム
            default_output = input_path.with_suffix(f".{output_format}")
            if default_output != output_path and default_output.exists():
                # 既存ファイルの処理
                if output_path.exists():
                    try:
                        output_path.unlink()  # 既存ファイルを削除
                        if args.verbose:
                            print(f"[info] Removed existing file: {output_path}", file=sys.stderr)
                    except OSError as e:
                        print(f"Error removing existing file {output_path}: {e}", file=sys.stderr)
                        sys.exit(1)
                
                # ファイルのリネーム（アトミック操作）
                try:
                    os.replace(str(default_output), str(output_path))
                    if args.verbose:
                        print(f"[info] Renamed {default_output} to {output_path}", file=sys.stderr)
                except OSError as e:
                    error_msg = f"Error renaming {default_output} to {output_path}: {e}"
                    if args.verbose:
                        print(f"[error] {error_msg}", file=sys.stderr)
                        # 権限エラーの詳細情報を提供
                        if e.errno == 13:  # Permission denied
                            print(f"[error] Permission denied. Check file permissions and disk space.", file=sys.stderr)
                        elif e.errno == 28:  # No space left on device
                            print(f"[error] No space left on device.", file=sys.stderr)
                        elif e.errno == 30:  # Read-only file system
                            print(f"[error] Read-only file system.", file=sys.stderr)
                    else:
                        print(f"Error: {error_msg}", file=sys.stderr)
                    sys.exit(1)
            
            if args.verbose:
                print(f"[info] Saved {output_format.upper()} to: {output_path}", file=sys.stderr)
        else:
            # テキスト形式で出力
            text = format_result(result, output_format)
            save_text_output(text, output_path)
            
            if args.verbose and output_path:
                print(f"[info] Saved text to: {output_path}", file=sys.stderr)
        
        if args.verbose:
            print("[info] Transcription completed successfully", file=sys.stderr)
    
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()