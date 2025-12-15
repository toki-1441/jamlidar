# Map-Aware DeepSeek-Jamba Model Structure

F1TENTH向けのEnd-to-End自律走行モデル **Map-Aware DeepSeek-Jamba** のコード構造概要です。

## 📂 ファイル構成

### 1. コアモデル定義
- **`model.py`**
    - **クラス**: `DeepSeekJamba`
    - **役割**: モデル全体の統合。入力シーケンス（初期位置、プロンプト、LiDAR）の構築、バックボーンへのパス、および各ヘッドへの出力振り分けを行います。

- **`config.py`**
    - **クラス**: `DeepSeekJambaConfig`
    - **役割**: モデルのハイパーパラメータ（層数、隠れ層サイズ、RoPE設定、マップトークン数など）を一元管理します。

### 2. バックボーン (Jamba Architecture)
- **`backbone.py`**
    - **クラス**: `DeepSeekJambaModel`, `JambaBlock`
    - **役割**: Mamba（SSM）と Attention（MLA）をハイブリッドで積層したメインネットワーク。`map_static_cache` を各層に伝播させるロジックを含みます。

- **`mla.py`**
    - **クラス**: `MultiHeadLatentAttention`
    - **役割**: **DeepSeek-MLA** の実装。
        - **Static Map Cache**: 事前に計算された地図特徴量を Key/Value として受け取り、現在の観測（Query）と照合します。
        - **RoPE**: 回転位置埋め込みにより、地図とLiDARの座標整合性を保ちます。

- **`moe.py`**
    - **クラス**: `DeepSeekMoE`
    - **役割**: **Mixture of Experts** の実装。計算効率を高めるため、トークンごとに最適なエキスパート（FFN）を選択して適用します。

### 3. 入出力層
- **`embedding.py`**
    - **クラス**: 
        - `MapEmbedding`: 地図情報の埋め込み（CNN/Projection）。
        - `InitPoseEmbedding`: 初期位置 $(x, y, \theta)$ の埋め込み。
        - `TrajectoryPromptEmbedding`: 軌道指示（Global Plan）の埋め込み（+ Positional Encoding）。
        - `LidarEmbedding`: LiDAR点群の圧縮と埋め込み（1D CNN）。
    - **役割**: 生データをモデルが扱えるトークン形式に変換します。

- **`head.py`**
    - **クラス**: 
        - `TrajectoryHead`: 局所経路 $(x, y)$ の出力。
        - `SpeedHead`: 目標速度 $v$ の出力。
        - `LocalizationHead`: 現在のグローバル自己位置 $(x, y, \theta)$ の出力。
    - **役割**: バックボーンの特徴量から最終的なタスク出力を生成します。

## 🔄 データフロー

1.  **Input**: `Map`, `InitPose`, `TrajectoryPrompt`, `LiDAR`
2.  **Embedding**: 各入力を `embedding.py` でトークン化。
3.  **Sequence**: `[InitPose, Prompt, LiDAR]` の順で結合。`Map` は `map_static_cache` として別経路で保持。
4.  **Backbone**: 
    - **Mamba Layer**: シーケンスの時系列特徴を抽出（推測航法）。
    - **Attention Layer (MLA)**: `map_static_cache` を参照し、自己位置を補正（スキャンマッチング）。
5.  **Heads**: 最終トークンの特徴量を用いて、制御指令と自己位置を同時予測。

## 🧪 テスト方法

モデルの順伝搬（Forward Pass）と出力形状の整合性を確認するためのスクリプトが用意されています。

### 実行コマンド

```bash
# プロジェクトルートまたは src ディレクトリにパスを通してから実行してください
export PYTHONPATH=$PYTHONPATH:/home/vesta-22/jamlidar/src
python3 src/jamlidar/model/verify_model.py
```

### 確認内容
スクリプトは以下の項目を検証します：
1.  ダミー入力（Map, Pose, Prompt, LiDAR）の生成
2.  モデルの初期化と推論実行
3.  出力テンソルの形状確認
    - **Trajectory**: `[Batch, 30, 2]`
    - **Speed**: `[Batch, 30, 1]`
    - **Localization**: `[Batch, 3]`

`Test Passed!` と表示されれば正常です。

### ベンチマーク結果 (参考)

CPU環境 (PyTorch Fallback) での実行結果例：
- **平均推論時間**: ~35 ms
- **推定周波数**: ~28 Hz

> [!NOTE]
> 現在の環境では `mamba_ssm` の高速なCUDAカーネルが使用できないため、PyTorchによる低速なフォールバック実装が動作しています。
> 本番環境（Jetson Orin + CUDA）で `mamba_ssm` を有効化すれば、さらなる高速化（100Hz以上）が見込まれます。
