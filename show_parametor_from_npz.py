import numpy as np
import sys
import os

def main():
    if len(sys.argv) != 2:
        print("使い方: python showParam.py <npzファイルパス>")
        return

    filepath = sys.argv[1]

    if not os.path.exists(filepath):
        print(f"ファイルが見つかりません: {filepath}")
        return

    try:
        data = np.load(filepath)
    except Exception as e:
        print(f"ファイルの読み込み中にエラーが発生しました: {e}")
        return

    print(f"{filepath} に含まれるパラメータ:")
    print("----------------------------------------")

    for key in data.files:
        print(f"{key}: shape={data[key].shape}, dtype={data[key].dtype}")
        print(data[key])
        print()

    # よく使われるカメラパラメータの強調表示
    if 'KKLeft' in data and 'KKRight' in data:
        print("左カメラの内部パラメータ (KKLeft):\n", data['KKLeft'], "\n")
        print("右カメラの内部パラメータ (KKRight):\n", data['KKRight'], "\n")

    if 'distCoeffsLeft' in data and 'distCoeffsRight' in data:
        print("左カメラの歪み係数 (distCoeffsLeft):\n", data['distCoeffsLeft'], "\n")
        print("右カメラの歪み係数 (distCoeffsRight):\n", data['distCoeffsRight'], "\n")

    if 'R' in data and 'T' in data:
        print("回転行列 (R):\n", data['R'], "\n")
        print("並進ベクトル (T):\n", data['T'], "\n")

if __name__ == "__main__":
    main()
