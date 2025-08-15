
# セットアップ

```bash
# 0) 任意：専用仮想環境
python3 -m venv ~/.venvs/whisp && source ~/.venvs/whisp/bin/activate
python -m pip install -U pip setuptools wheel

# 1) ffmpeg（必須）
brew install ffmpeg

# 2) PyTorch（macOSはMPS対応ビルドがデフォルト）
pip install torch  # torchvision/torchaudioは不要（whisperには非必須）

# 3) Whisper (OSS)
pip install -U openai-whisper

# 4) MPSフォールバック（MPSで未実装演算があってもCPUに自動フォールバック）
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 5) 動作確認
python - <<'PY'
import torch
print("Python:", torch.__version__)
print("MPS available:", getattr(torch.backends,"mps",None) and torch.backends.mps.is_available())
PY
```

> 出力で `MPS available: True` なら、Apple SiliconのGPU(M1/M2/M3/M4)を使えます。

---

# 使い方（前回CLIそのまま + 推奨オプション）

iOSボイスメモ（.m4a）はそのままOKです。

```bash
# テキストを標準出力へ（> で保存も可）
python transcribe.py ~/VoiceMemos/2025-08-10.m4a --language ja --model medium > transcript.txt

# ファイルへ保存（形式は拡張子から自動推定）
python transcribe.py ~/VoiceMemos/2025-08-10.m4a -o transcript.txt --language ja

# 字幕も欲しい場合（時刻入り）
python transcribe.py ~/VoiceMemos/2025-08-10.m4a -o out.srt --format srt --language ja

# 品質優先（MPS/GPUがTrueなら large も現実的）
python transcribe.py ~/VoiceMemos/2025-08-10.m4a --language ja --model large
```

> **日本語中心＋英語混じり**なら `--language ja` を基本推奨（英語部分は英語のまま出ます）。完全自動判定にしたい場合は `--language auto` でもOK。

---

# mac向けの軽い最適化（差分）

前回お渡しした `transcribe.py` に、**半精度(fp16)をデバイスで自動切り替え**する1行を足すと安定します（古いMPSでNaNが出る場合の保険）。

```python
# transcribe_kwargs の直後あたりに追加（または置き換え）
use_fp16 = (device != "cpu")  # MPS/GPUでは基本True、CPUはFalse
transcribe_kwargs["fp16"] = use_fp16
```

> もしMPSで精度や安定性に違和感があれば、一時的に `--device mps` 固定＋ `fp16=False`（上を `False` に）にして挙動を確認すると良いです。

---

# 参考：最小要件リマインド

* **ffmpeg** が PATH にあること（`ffmpeg -version`）
* 初回はモデル自動DLで時間がかかります（`small/medium/large` の順にサイズ・時間↑）
* **CPUだけ**で回す場合は `--model small` か `medium` を。`large` は重めです。

