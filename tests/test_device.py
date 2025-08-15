import unittest
from unittest.mock import patch, MagicMock
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.device import pick_device, get_device_config


class TestDeviceSelection(unittest.TestCase):
    
    @patch('torch.cuda.is_available')
    @patch('torch.backends.mps.is_available')
    def test_cuda_available(self, mock_mps, mock_cuda):
        """CUDA利用可能な場合、CUDAを選択"""
        mock_cuda.return_value = True
        mock_mps.return_value = False
        
        device = pick_device()
        self.assertEqual(device, "cuda")
    
    @patch('torch.cuda.is_available')
    @patch('torch.backends.mps.is_available')
    def test_mps_available_no_cuda(self, mock_mps, mock_cuda):
        """CUDAなし、MPS利用可能な場合、MPSを選択"""
        mock_cuda.return_value = False
        mock_mps.return_value = True
        
        device = pick_device()
        self.assertEqual(device, "mps")
    
    @patch('torch.cuda.is_available')
    @patch('torch.backends.mps.is_available')
    def test_cpu_fallback(self, mock_mps, mock_cuda):
        """CUDA/MPS両方なしの場合、CPUを選択"""
        mock_cuda.return_value = False
        mock_mps.return_value = False
        
        device = pick_device()
        self.assertEqual(device, "cpu")
    
    def test_explicit_device_choice(self):
        """明示的なデバイス指定を優先"""
        device = pick_device("cpu")
        self.assertEqual(device, "cpu")
        
        device = pick_device("cuda")
        self.assertEqual(device, "cuda")
    
    @patch('torch.cuda.is_available')
    @patch('torch.backends.mps.is_available')
    def test_mps_environment_setup(self, mock_mps, mock_cuda):
        """MPS選択時に環境変数を設定"""
        mock_cuda.return_value = False
        mock_mps.return_value = True
        
        with patch.dict(os.environ, {}, clear=True):
            device = pick_device()
            self.assertEqual(device, "mps")
            self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")


class TestDeviceConfig(unittest.TestCase):
    
    def test_fp16_config_for_gpu(self):
        """GPU/MPSではfp16を有効化"""
        config = get_device_config("cuda")
        self.assertTrue(config["fp16"])
        
        config = get_device_config("mps")
        self.assertTrue(config["fp16"])
    
    def test_fp16_config_for_cpu(self):
        """CPUではfp16を無効化"""
        config = get_device_config("cpu")
        self.assertFalse(config["fp16"])
    
    def test_thread_config(self):
        """スレッド数設定のテスト"""
        config = get_device_config("cpu", threads=4)
        self.assertEqual(config["threads"], 4)
        
        config = get_device_config("cuda", threads=4)
        self.assertIsNone(config.get("threads"))


if __name__ == '__main__':
    unittest.main()