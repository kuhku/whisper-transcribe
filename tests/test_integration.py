#!/usr/bin/env python3
"""
統合テストスクリプト
"""
import unittest
import subprocess
import tempfile
import os
import sys
import shutil
from pathlib import Path

# プロジェクトルートのパスを設定
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestCLIIntegration(unittest.TestCase):
    """CLIの統合テスト"""
    
    @classmethod
    def setUpClass(cls):
        """テスト用音声ファイルの準備"""
        # ffmpegの可用性をチェック
        if shutil.which("ffmpeg") is None:
            raise unittest.SkipTest("ffmpeg is not installed or not available in PATH")
        
        cls.test_audio = PROJECT_ROOT / "test_audio.wav"
        if not cls.test_audio.exists():
            # サンプル音声を生成（サイン波）
            subprocess.run([
                "ffmpeg", "-f", "lavfi", 
                "-i", "sine=frequency=440:duration=2",
                "-ar", "44100", "-ac", "1",
                str(cls.test_audio)
            ], capture_output=True, check=True)
    
    def test_help_command(self):
        """ヘルプ表示のテスト"""
        result = subprocess.run(
            ["python", "transcribe.py", "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("Whisper transcription CLI", result.stdout)
    
    def test_invalid_input_file(self):
        """存在しないファイルでエラー"""
        result = subprocess.run(
            ["python", "transcribe.py", "nonexistent.m4a"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Error:", result.stderr)
    
    def test_unsupported_format(self):
        """サポートされない形式でエラー"""
        with tempfile.NamedTemporaryFile(suffix=".xyz") as tmp:
            result = subprocess.run(
                ["python", "transcribe.py", tmp.name],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unsupported", result.stderr)
    
    def test_basic_transcription(self):
        """基本的な文字起こし処理"""
        result = subprocess.run(
            ["python", "transcribe.py", str(self.test_audio), 
             "--model", "tiny", "--device", "cpu"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=60
        )
        self.assertEqual(result.returncode, 0)
        # サイン波なので出力は空またはノイズのみ
    
    def test_output_to_file(self):
        """ファイル出力のテスト"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "output.txt"
            result = subprocess.run(
                ["python", "transcribe.py", str(self.test_audio),
                 "-o", str(output_path),
                 "--model", "tiny", "--device", "cpu"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=60
            )
            self.assertEqual(result.returncode, 0)
            self.assertTrue(output_path.exists())
    
    def test_verbose_output(self):
        """詳細出力のテスト"""
        result = subprocess.run(
            ["python", "transcribe.py", str(self.test_audio),
             "--model", "tiny", "--device", "cpu", "--verbose"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=60
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("[info]", result.stderr)
        self.assertIn("device", result.stderr.lower())


if __name__ == "__main__":
    # テストの実行
    print("Running integration tests...")
    unittest.main(verbosity=2)