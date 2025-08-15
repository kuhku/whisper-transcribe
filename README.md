# Whisper Transcribe CLI

OpenAI Whisperを使用した音声文字起こしCLIツール。日本語・英語混在の音声ファイルを高精度でテキスト化します。

## 特徴

- 🎯 **日本語・英語混在対応** - コードスイッチングにも対応
- 🚀 **自動デバイス選択** - CUDA → MPS (Apple Silicon) → CPU の優先順で自動選択
- 📝 **複数出力形式** - プレーンテキスト (txt)、字幕 (srt/vtt) に対応
- 🔧 **柔軟な設定** - モデルサイズ、言語、初期プロンプトなど細かく調整可能
- 🛡️ **ローカル処理** - 音声データは外部送信されません

## インストール

### 1. 前提条件

- Python 3.9以上
- ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
choco install ffmpeg
```

### 2. Python環境のセットアップ

```bash
# リポジトリのクローン
git clone https://github.com/yourusername/whisper-transcribe.git
cd whisper-transcribe

# 仮想環境の作成（推奨）
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 依存パッケージのインストール
pip install -r requirements.txt
```

### 3. Apple Silicon Mac (M1/M2/M3/M4) での使用について

**重要**: 現在、PyTorch 2.8.0のSparseMPSバックエンドに互換性問題があるため、MPS (Metal Performance Shaders) は一時的に無効化されており、CPUモードで動作します。

#### CPU性能を最大化するための設定:

```bash
# Apple SiliconのCPUコアを最大限活用
# M1: 8コア, M1 Pro/Max: 10コア, M2: 8コア, M2 Pro: 10-12コア, M2 Max: 12コア
# M3: 8コア, M3 Pro: 11-12コア, M3 Max: 14-16コア
# M4: 10コア, M4 Pro: 12-14コア, M4 Max: 14-16コア

# 例: M4 Macの場合
python transcribe.py audio.m4a --language ja --model medium --threads 10

# メモリを潤沢に使って高速化
export OMP_NUM_THREADS=10  # OpenMPスレッド数
export MKL_NUM_THREADS=10  # MKLスレッド数（インストールされている場合）
```

**注意**: PyTorchの将来のバージョンでMPSサポートが修正され次第、GPUアクセラレーションが利用可能になります。

## 使い方

### 基本的な使用方法

```bash
# 標準出力へテキスト出力
python transcribe.py voice.m4a

# ファイルに保存
python transcribe.py voice.m4a -o transcript.txt

# 日本語音声として処理（推奨）
python transcribe.py voice.m4a --language ja -o transcript.txt
```

### 詳細な設定例

```bash
# 高精度モデルを使用（GPU/MPS推奨）
python transcribe.py voice.m4a --model large --language ja

# 字幕ファイルの生成
python transcribe.py voice.m4a --format srt -o subtitles.srt

# CPUで軽量モデルを使用
python transcribe.py voice.m4a --model small --device cpu --threads 4

# 句読点の書式を指定
python transcribe.py voice.m4a --language ja --initial-prompt "句読点は、。を使用"

# 詳細ログ付きで実行
python transcribe.py voice.m4a --verbose --language ja
```

## コマンドラインオプション

| オプション | 説明 | デフォルト |
|------------|------|------------|
| `input` | 音声ファイルパス（必須） | - |
| `-o, --output` | 出力ファイルパス | 標準出力 |
| `--format` | 出力形式 (txt/srt/vtt) | txt |
| `--model` | モデルサイズ (tiny/base/small/medium/large) | medium |
| `--language` | 言語コード (auto/ja/en等) | auto |
| `--task` | タスク (transcribe/translate) | transcribe |
| `--device` | デバイス (auto/cpu/cuda/mps) | auto |
| `--threads` | CPUスレッド数 | システム既定 |
| `--initial-prompt` | 初期プロンプト | なし |
| `--verbose` | 詳細ログ表示 | False |

## モデルの選択指針

| モデル | サイズ | 用途 | 推奨環境 | M4 Macでの処理時間目安 (10分音声) |
|--------|--------|------|----------|-----------------------------------|
| tiny | 39 MB | 高速処理、概要把握 | CPU | 約30秒 |
| base | 74 MB | バランス型 | CPU | 約1分 |
| small | 244 MB | 一般的な用途 | CPU | 約2-3分 |
| medium | 769 MB | 高精度 | CPU (現在) | 約5-7分 |
| large | 1550 MB | 最高精度 | CPU (現在) | 約10-15分 |

## サポートする音声形式

- `.m4a` - iOSボイスメモ標準形式
- `.mp4` - 動画ファイル
- `.wav` - 非圧縮音声
- `.mp3` - 圧縮音声
- `.caf` - Core Audio Format
- `.aac` - Advanced Audio Coding
- `.flac` - 可逆圧縮音声
- `.ogg` / `.opus` - Ogg Vorbis/Opus

## プロジェクト構成

```
whisper-transcribe/
├── transcribe.py        # CLIエントリポイント
├── src/
│   ├── device.py       # デバイス自動判定
│   ├── io_utils.py     # 入出力処理
│   └── transcriber.py  # Whisperラッパー
├── tests/              # テストコード
├── requirements.txt    # 依存パッケージ
└── README.md          # このファイル
```

## テスト実行

```bash
# ユニットテスト
python -m unittest discover tests

# 統合テスト
python tests/test_integration.py
```

## トラブルシューティング

### ffmpegが見つからない

```
Error: ffmpeg is required but not found in PATH.
```

→ ffmpegをインストールしてください（インストール方法は上記参照）

### メモリ不足エラー

```
Out of memory loading model 'large' on mps.
```

→ より小さいモデル（small/medium）を使用するか、CPUモードで実行してください

### Apple Silicon Macでのパフォーマンス最適化

```bash
# CPUパフォーマンスを最大化する設定
export OMP_NUM_THREADS=10  # M4の場合
export VECLIB_MAXIMUM_THREADS=10

# 高速処理（精度と速度のバランス）
python transcribe.py audio.m4a --language ja --model small --threads 10

# 最高精度（時間に余裕がある場合）
python transcribe.py audio.m4a --language ja --model large --threads 10
```

**MPSサポート状況**: PyTorch 2.8.0の`SparseMPS`バックエンドの問題により、現在MPSは無効化されています。将来のPyTorchアップデートで修正予定です。

## ライセンス

MIT License

## 謝辞

このツールは [OpenAI Whisper](https://github.com/openai/whisper) を使用しています。