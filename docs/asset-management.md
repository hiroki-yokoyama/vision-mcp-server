# Asset Management Guide

本サーバは `config/server.toml` の設定に基づき、`artifacts/` ディレクトリ内の GGUF ファイルと `.mmproj` ファイルを利用します。初回セットアップ時は既存の資産をコピーし、不足している場合のみ Hugging Face Hub から自動ダウンロードされます。

## 初期コピー

1. 元プロジェクトと同じ階層に本プロジェクトを配置します。
2. PowerShell で以下を実行します。
   ```powershell
   robocopy ..\SmolVLM-llama-cpp\artifacts .\artifacts /E
   ```

## 自動ダウンロード

- サーバ起動時に設定ファイルで指定されたファイルが存在しない場合、`huggingface-hub` を用いて自動ダウンロードします。
- Windows で社内プロキシを使用する場合は `HF_ENDPOINT` や `HF_TOKEN` を環境変数で設定してください。
- ダウンロード先は `download_dir`（既定値: `artifacts`）です。

## カスタムモデルへの切り替え

1. `config/server.toml` の `model` セクションを書き換え、`repo_id`・`model_file`・`mmproj_file` を指定してください。
2. 必要に応じて `.imatrix` 等の補助ファイルも `artifacts/` に配置し、`service.py` のロジックを拡張してください。
3. 設定を反映するにはサーバを再起動します。
