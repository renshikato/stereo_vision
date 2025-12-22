# Stereo Vision Project

本プロジェクトは、標準的なレンズを搭載したステレオカメラを用いて、キャリブレーション、画像の平行化、視差マップの生成、および3Dポイントクラウドの可視化を行うためのPythonスクリプト群である。

## 1. 実行環境

本プロジェクトは、以下の環境での動作を想定している。

- **Python**: 3.10 以上
- **主な依存ライブラリ**:
    - `opencv-python` (<= 4.11): 画像処理およびステレオビジョンアルゴリズム
    - `numpy`: 行列演算およびパラメータの保存・管理
    - `matplotlib`: 3Dプロットによる簡易可視化
    - `open3d`: ポイントクラウドの詳細な3D可視化

## 2. 各プログラムの役割

リポジトリに含まれる各スクリプトの役割は以下の通りである。

### 2.1 データ収集とキャリブレーション
- **`calibrate_mamually.py`**: カメラから映像をリアルタイムで取得し、任意のタイミングでチェッカーボード画像をキャプチャして保存する。
- **`stereo_calibration.py`**: 保存された左右の画像ペアから、カメラの内部パラメータ、歪み係数、およびカメラ間の位置関係（回転行列・並進ベクトル）を計算し、`.npz`形式で保存する。

### 2.2 画像補正と視差計算
- **`stereo_rectification.py`**: キャリブレーション結果を読み込み、左右の画像が水平かつ平行になるよう画像を補正（平行化）し、3D復元に必要な投影行列 Q を生成する。
- **`stereo_sgbm.py`**: Semi-Global Block Matching (SGBM) アルゴリズムを用い、平行化された画像から視差（Disparity）を算出して保存する。

### 2.3 3D可視化と解析
- **`make_disparity_map.py`**: 視差マップの生成、深度情報の計算、およびMatplotlibを用いた簡易的な3Dポイントクラウドの描画を一括して行う。
- **`disparity2viz3d.py`**: Open3Dライブラリを使用し、視差マップと補正済み画像から高品質なカラー付き3Dポイントクラウドを生成・表示する。
- **`show_parametor_from_npz.py`**: 保存された`.npz`ファイルの中身（行列データ等）をコンソール上で確認するためのデバッグ用ツールである。

## 3. 基本的な使用フロー

1.  **キャリブレーション画像の収集**: `calibrate_mamually.py` を使用して、チェッカーボードを様々な角度・位置で撮影する。
2.  **パラメータの算出**: `stereo_calibration.py` を実行してカメラパラメータを取得する。
3.  **画像の平行化**: `stereo_rectification.py` を実行し、視差計算に適した補正画像を作成する。
4.  **視差マップと3D可視化**: `stereo_sgbm.py` や `disparity2viz3d.py` を用いて、対象物の深度情報を取得し、3D空間上で確認する。

## 4. 注意事項

- **チェッカーボードの設定**: 使用するボードの交点数や1マスのサイズに合わせて、`stereo_calibration.py` や `calibrate_mamually.py` 内の設定値を調整すること。
- **アルゴリズムの調整**: 視差計算の精度を向上させるため、環境に応じて `numDisparities` や `blockSize` などのパラメータの最適化を推奨する。

---

### 参照URL
- [OpenCV: Stereo Calibration and Scene Reconstruction](https://docs.opencv.org/4.x/dd/d53/tutorial_py_depthmap.html)
- [Open3D: Geometry Tutorial](http://www.open3d.org/docs/release/tutorial/geometry/pointcloud.html)
