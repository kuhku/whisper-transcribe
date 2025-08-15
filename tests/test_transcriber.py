import unittest
from unittest.mock import patch, MagicMock, call
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.transcriber import (
    WhisperTranscriber,
    TranscriptionOptions,
    format_result
)


class TestTranscriptionOptions(unittest.TestCase):
    
    def test_default_options(self):
        """デフォルトオプションの確認"""
        options = TranscriptionOptions()
        self.assertEqual(options.language, "auto")
        self.assertEqual(options.task, "transcribe")
        self.assertEqual(options.temperature, 0.0)
        self.assertTrue(options.condition_on_previous_text)
        self.assertIsNone(options.initial_prompt)
    
    def test_custom_options(self):
        """カスタムオプションの設定"""
        options = TranscriptionOptions(
            language="ja",
            task="translate",
            initial_prompt="句読点は、。を使用"
        )
        self.assertEqual(options.language, "ja")
        self.assertEqual(options.task, "translate")
        self.assertEqual(options.initial_prompt, "句読点は、。を使用")


class TestWhisperTranscriber(unittest.TestCase):
    
    @patch('whisper.load_model')
    def test_load_model(self, mock_load):
        """モデルの読み込み"""
        mock_model = MagicMock()
        mock_load.return_value = mock_model
        
        transcriber = WhisperTranscriber("medium", "cpu")
        
        mock_load.assert_called_once_with("medium", device="cpu")
        self.assertEqual(transcriber.model, mock_model)
    
    @patch('whisper.load_model')
    def test_transcribe_basic(self, mock_load):
        """基本的な文字起こし"""
        mock_model = MagicMock()
        mock_result = {
            "text": "これはテストです。",
            "segments": [],
            "language": "ja"
        }
        mock_model.transcribe.return_value = mock_result
        mock_load.return_value = mock_model
        
        transcriber = WhisperTranscriber("medium", "cpu")
        options = TranscriptionOptions(language="ja")
        
        result = transcriber.transcribe("test.m4a", options)
        
        self.assertEqual(result["text"], "これはテストです。")
        mock_model.transcribe.assert_called_once()
    
    @patch('whisper.load_model')
    def test_transcribe_with_fp16(self, mock_load):
        """fp16設定での文字起こし"""
        mock_model = MagicMock()
        mock_result = {"text": "Test", "segments": []}
        mock_model.transcribe.return_value = mock_result
        mock_load.return_value = mock_model
        
        transcriber = WhisperTranscriber("medium", "cuda", fp16=True)
        options = TranscriptionOptions()
        
        result = transcriber.transcribe("test.m4a", options)
        
        # fp16がtrueで呼ばれていることを確認
        args, kwargs = mock_model.transcribe.call_args
        self.assertTrue(kwargs.get("fp16", False))
    
    @patch('whisper.load_model')
    def test_verbose_output(self, mock_load):
        """詳細出力の制御"""
        mock_model = MagicMock()
        mock_result = {"text": "Test"}
        mock_model.transcribe.return_value = mock_result
        mock_load.return_value = mock_model
        
        transcriber = WhisperTranscriber("medium", "cpu")
        options = TranscriptionOptions()
        
        # verbose=Falseで呼び出し
        transcriber.transcribe("test.m4a", options, verbose=False)
        args, kwargs = mock_model.transcribe.call_args
        self.assertFalse(kwargs.get("verbose", True))
        
        # verbose=Trueで呼び出し
        transcriber.transcribe("test.m4a", options, verbose=True)
        args, kwargs = mock_model.transcribe.call_args
        self.assertTrue(kwargs.get("verbose", False))


class TestResultFormatting(unittest.TestCase):
    
    def test_format_text_result(self):
        """テキスト形式の結果フォーマット"""
        result = {
            "text": "  これはテストです。  ",
            "segments": [
                {"text": "これは", "start": 0.0, "end": 1.0},
                {"text": "テストです。", "start": 1.0, "end": 2.0}
            ]
        }
        
        formatted = format_result(result, "txt")
        self.assertEqual(formatted, "これはテストです。")
    
    def test_format_with_empty_result(self):
        """空の結果のフォーマット"""
        result = {"text": ""}
        formatted = format_result(result, "txt")
        self.assertEqual(formatted, "")


if __name__ == '__main__':
    unittest.main()