import unittest
from pathlib import Path
import tempfile
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.io_utils import (
    validate_input_file,
    infer_output_format,
    determine_output_path,
    save_text_output,
    check_ffmpeg_available,
    AudioFileError
)


class TestInputValidation(unittest.TestCase):
    
    def test_validate_existing_audio_file(self):
        """存在する音声ファイルの検証"""
        with tempfile.NamedTemporaryFile(suffix=".m4a") as tmp:
            result = validate_input_file(Path(tmp.name))
            self.assertTrue(result)
    
    def test_validate_nonexistent_file(self):
        """存在しないファイルでエラー"""
        with self.assertRaises(FileNotFoundError):
            validate_input_file(Path("/nonexistent/file.m4a"))
    
    def test_validate_supported_extensions(self):
        """サポートされる拡張子の確認"""
        supported = [".m4a", ".mp4", ".wav", ".mp3", ".caf", ".aac"]
        for ext in supported:
            with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
                result = validate_input_file(Path(tmp.name))
                self.assertTrue(result)
    
    def test_validate_unsupported_extension(self):
        """サポートされない拡張子でエラー"""
        with tempfile.NamedTemporaryFile(suffix=".xyz") as tmp:
            with self.assertRaises(AudioFileError):
                validate_input_file(Path(tmp.name))


class TestFormatInference(unittest.TestCase):
    
    def test_infer_from_extension(self):
        """拡張子から形式を推論"""
        self.assertEqual(infer_output_format(Path("output.txt"), None), "txt")
        self.assertEqual(infer_output_format(Path("output.srt"), None), "srt")
        self.assertEqual(infer_output_format(Path("output.vtt"), None), "vtt")
    
    def test_explicit_format_priority(self):
        """明示的な形式指定を優先"""
        self.assertEqual(infer_output_format(Path("output.txt"), "srt"), "srt")
        self.assertEqual(infer_output_format(Path("output.srt"), "vtt"), "vtt")
    
    def test_default_format(self):
        """デフォルト形式はtxt"""
        self.assertEqual(infer_output_format(None, None), "txt")
        self.assertEqual(infer_output_format(Path("output.xyz"), None), "txt")


class TestOutputPath(unittest.TestCase):
    
    def test_determine_output_path_with_extension(self):
        """出力パスと拡張子の決定"""
        path = determine_output_path("output.txt", "txt")
        self.assertEqual(path.name, "output.txt")
        
        path = determine_output_path("output", "srt")
        self.assertEqual(path.name, "output.srt")
    
    def test_determine_output_path_none(self):
        """出力パスなしの場合None"""
        path = determine_output_path(None, "txt")
        self.assertIsNone(path)


class TestTextOutput(unittest.TestCase):
    
    def test_save_text_to_file(self):
        """テキストをファイルに保存"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "output.txt"
            text = "This is a test transcript."
            
            save_text_output(text, output_path)
            
            self.assertTrue(output_path.exists())
            self.assertEqual(output_path.read_text(encoding="utf-8").strip(), text)
    
    def test_save_text_to_stdout(self):
        """標準出力への出力"""
        import io
        from unittest.mock import patch
        
        text = "This is a test transcript."
        
        with patch('sys.stdout', new_callable=io.StringIO) as mock_stdout:
            save_text_output(text, None)
            self.assertEqual(mock_stdout.getvalue().strip(), text)


class TestFFmpegCheck(unittest.TestCase):
    
    def test_ffmpeg_check(self):
        """ffmpegの存在確認"""
        # この環境にffmpegがあるかどうかに依存するため、
        # 結果を確認せず、関数が正常に動作することだけ確認
        try:
            result = check_ffmpeg_available()
            self.assertIsInstance(result, bool)
        except Exception as e:
            self.fail(f"check_ffmpeg_available raised {e}")


if __name__ == '__main__':
    unittest.main()