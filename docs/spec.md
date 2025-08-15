
# 目的と前提

* **入力**：iOSボイスメモなどの音声ファイル（m4a/mp4/wav/caf など）
* **出力**：プレーンテキスト（標準出力 or `.txt`）、必要に応じて `.srt`/`.vtt`
* **言語**：主に日本語、時々英語（コードスイッチ想定）
* **実行環境**：Python 3.9+ / macOS (M1/M2 可)、Windows/Linux でもOK
* **モデル**：`openai-whisper`（PyTorch版）。GPU(MPS/CUDA)があれば自動利用

---

# 全体構成

```
whisper-transcribe/
├─ README.md
├─ pyproject.toml or requirements.txt
├─ transcribe.py        # エントリポイント（CLI）
└─ src/
   ├─ device.py         # デバイス自動判定（cpu/cuda/mps）
   ├─ io_utils.py       # 入出力（拡張子判定、出力パス決定）
   └─ transcriber.py    # Whisper呼び出し・オプション整理
```

> **最小構成**なら `transcribe.py` 1ファイルでもOK（下にサンプル実装あり）。

---

# 依存関係

* Pythonパッケージ

  * `openai-whisper`（本体）
  * `torch`（バックエンド。MPS/CUDA 対応版を各環境に合わせて）
* 外部コマンド

  * `ffmpeg`（whisper内部で使う）

> macOS: `brew install ffmpeg`
> Windows: `choco install ffmpeg` など

---

# CLI 仕様（推奨）

```
usage: transcribe.py [-h] [-o OUTPUT] [--format {txt,srt,vtt}]
                     [--model MODEL] [--language {auto,ja,en,...}]
                     [--task {transcribe,translate}] [--device {auto,cpu,cuda,mps}]
                     [--threads N] [--no-timestamps]
                     [--initial-prompt TEXT] [--verbose]
                     INPUT_PATH
```

* 位置引数

  * `INPUT_PATH`：音声ファイルのパス
* 主なオプション

  * `-o, --output`：出力ファイルパス（未指定なら**標準出力にプレーンテキスト**）
  * `--format`：`txt`（既定）/`srt`/`vtt`
    ↳ `-o` を付けた場合は拡張子からも自動判定
  * `--model`：`small` / `medium` / `large`（or `large-v3` が手元にあるなら推奨）

    * **CPU**なら `small` or `medium`、**GPU/MPS**なら `large` 系がおすすめ
  * `--language`：`auto`（既定）か、`ja` を指定

    * **日本語中心＋英語混じり**なら `ja` 固定が安定しやすい（英語はそのまま英語で出ます）
  * `--task`：`transcribe`（既定、原文言語のまま文字起こし）

    * 翻訳が欲しいときは `translate`（日本語→英語などモデルに依存）
  * `--device`：`auto`（既定。`cuda`→`mps`→`cpu`の優先順で自動）
  * `--threads`：CPU実行時のスレッド数（デフォルトはOS既定）
  * `--no-timestamps`：`.txt` 出力でセグメント時刻を抑止（通常はテキストのみ）
  * `--initial-prompt`：句読点や固有名詞の出し方を軽く誘導したい時のプロンプト
  * `--verbose`：進捗やモデル読み込みのログを表示

---

# 振る舞い（要点）

1. **デバイス自動判定**：`cuda` → `mps` → `cpu` の順で利用可能なものを選択
2. **モデル読み込み**：`whisper.load_model(model_name, device=device)`
3. **言語設定**：

   * 既定は `auto`（自動判定）。日本語中心で英語混在なら **`ja` 指定推奨**
4. **推論**：`model.transcribe(audio_path, task=..., language=..., verbose=False, temperature=0.0, condition_on_previous_text=True)`

   * 長尺でも自動で分割処理
5. **出力**：

   * `--format txt`：標準出力に全文（`-o` があればファイル保存）
   * `--format srt` / `vtt`：セグメント時刻付き字幕として保存（`whisper.utils.get_writer` を利用）

---

# 設計上の判断ポイント

* **言語指定**：

  * 混在時も、**主言語が日本語なら `--language ja`** が一番破綻しにくいです。
  * 完全自動にしたい場合は `auto` でもOK（英語だけの短い断片が多い場合は `auto` が有利なことも）。
* **モデル選定**：

  * 品質最優先：`large`（GPU/MPSがあるなら）
  * バランス：`medium`
  * 速度優先/CPU：`small`
* **精度/速度のトレードオフ**：

  * CPUで `large` は現実的でないことも。M1/M2 なら `mps` で `medium`/`large`が実用。
* **出力形式**：

  * 共有や見直し用に `.srt` を併産出できるようにしておくと便利。

---

# エラーハンドリング

* 入力ファイル存在チェック・拡張子チェック（m4a/mp4/wav は問題なし）
* `ffmpeg` の存在確認（なければ明確に案内）
* モデル未ダウンロード時は初回に自動取得（時間がかかる旨を表示）
* デバイス未対応（例：MPS非対応の古いPyTorch）→ CPUにフォールバック

---

# セキュリティ/運用メモ

* ローカル実行のため**音声は外部送信されない**（プライバシー的に安心）
* 長時間録音（>2h）は**一度WAVへ変換**してから実行すると安定する場合あり
* 固有名詞の揺れは `--initial-prompt` で軽減可能（例：「句読点は、。を使用」など）

---

# 例：使い方（想定）

```bash
# 1) 最小：標準出力へ（> で保存可能）
python transcribe.py Voice_2025-08-10.m4a > transcript.txt

# 2) 明示的にファイル保存（形式は自動判定）
python transcribe.py Voice_2025-08-10.m4a -o transcript.txt

# 3) 字幕ファイル（SRT）も欲しい
python transcribe.py Voice_2025-08-10.m4a --format srt -o transcript.srt

# 4) 日本語中心＋英語混在（精度重視：large, M1/M2ならmps自動）
python transcribe.py Voice_2025-08-10.m4a --language ja --model large

# 5) CPUで軽めに
python transcribe.py Voice_2025-08-10.m4a --language ja --model small --threads 4
```

---

# 参考実装（1ファイル版・そのまま使えます）

> *依存*: `pip install openai-whisper` / `pip install torch` / `ffmpeg` を導入済みであること

```python
# transcribe.py
import argparse
import os
import sys
from pathlib import Path

import torch
import whisper
from whisper.utils import get_writer

def pick_device(user_choice: str = "auto") -> str:
    if user_choice != "auto":
        return user_choice
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # 推論の一部演算がCPUにフォールバックすることがあるが実用上OK
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"

def infer_format(output_path: Path, explicit_format: str | None) -> str:
    if explicit_format:
        return explicit_format
    if output_path:
        ext = output_path.suffix.lower().lstrip(".")
        if ext in {"txt", "srt", "vtt"}:
            return ext
    return "txt"

def ensure_ffmpeg_hint():
    # whisper は ffmpeg に依存。失敗時のヒントを出すだけ（有無の厳密判定は省略）
    pass

def main():
    p = argparse.ArgumentParser(description="Whisper transcription CLI (JA + occasional EN)")
    p.add_argument("input", help="path to audio file (m4a/mp4/wav/caf...)")
    p.add_argument("-o", "--output", help="output file path (default: stdout for txt)")
    p.add_argument("--format", choices=["txt", "srt", "vtt"], help="output format")
    p.add_argument("--model", default="medium", help="whisper model (e.g., small, medium, large)")
    p.add_argument("--language", default="auto", help="auto or language code (e.g., ja, en)")
    p.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--threads", type=int, help="CPU threads (optional)")
    p.add_argument("--no-timestamps", action="store_true", help="suppress timestamps in txt output")
    p.add_argument("--initial-prompt", default=None, help="optional style/term bias prompt")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    device = pick_device(args.device)
    if args.verbose:
        print(f"[info] device = {device}", file=sys.stderr)
        print(f"[info] loading model = {args.model}", file=sys.stderr)

    if args.threads and device == "cpu":
        torch.set_num_threads(args.threads)

    try:
        model = whisper.load_model(args.model, device=device)
    except Exception as e:
        print(f"Failed to load model '{args.model}': {e}", file=sys.stderr)
        sys.exit(2)

    transcribe_kwargs = {
        "task": args.task,
        "verbose": args.verbose,
        "temperature": 0.0,
        "condition_on_previous_text": True,
    }
    if args.language != "auto":
        transcribe_kwargs["language"] = args.language
    if args.initial_prompt:
        transcribe_kwargs["initial_prompt"] = args.initial_prompt

    if args.verbose:
        print(f"[info] transcribing: {in_path.name}", file=sys.stderr)

    try:
        result = model.transcribe(str(in_path), **transcribe_kwargs)
    except Exception as e:
        print(f"Transcription failed: {e}", file=sys.stderr)
        sys.exit(3)

    # Decide output
    out_path = Path(args.output).expanduser() if args.output else None
    out_format = infer_format(out_path, args.format)

    if out_format in {"srt", "vtt"}:
        # Use whisper's writer helpers
        out_dir = out_path.parent if out_path else Path(".")
        # basename は入力ファイル名基準。任意名で保存したい場合は rename する。
        writer = get_writer(out_format, str(out_dir))
        writer(result, str(in_path))  # 例: input.srt / input.vtt
        if out_path and out_path.stem != in_path.stem:
            # 期待のファイル名にリネーム
            default_path = out_dir / f"{in_path.stem}.{out_format}"
            if default_path.exists():
                default_path.rename(out_path)
        if args.verbose:
            print(f"[ok] saved {out_format} -> {out_path or out_dir}", file=sys.stderr)
    else:
        # txt（標準出力またはファイル）
        text = result.get("text", "").strip()
        if args.no_timestamps:
            pass  # 既定で segment 結合の全文のみ
        # もしタイムスタンプ付きの行形式が欲しい場合はここで segments を整形
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text + "\n", encoding="utf-8")
            if args.verbose:
                print(f"[ok] saved txt -> {out_path}", file=sys.stderr)
        else:
            # stdout
            sys.stdout.write(text + "\n")

if __name__ == "__main__":
    main()
```

---

# チューニングのヒント

* **M1/M2**：自動で `mps` を掴みます。`--model large` でも行けますが、メモリに余裕がない場合は `medium`。
* **精度重視**：`--language ja --model large`、`--initial-prompt` で句読点や書式を軽く誘導
* **速度重視（CPU）**：`--model small --threads 4` など

---

# 今後の拡張アイデア

* **フォルダ一括処理**（ディレクトリを渡したら全ファイルをループ）
* **JSON出力**（セグメントごとの時刻・信頼度を含む）
* **辞書（固有名詞補正）**：後処理で簡易置換表を噛ませる
* **話者分離（ダイアライゼーション）**：`pyannote.audio` 等の外部と連携（Whisper単体では話者区別はしない）

