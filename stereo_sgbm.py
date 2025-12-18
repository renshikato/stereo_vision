import cv2 as cv
import numpy as np
import os
import re

def ReadRectifiedImagePairs(rectifiedDataDir='./stereoRect'):
    files = sorted(os.listdir(rectifiedDataDir))
    left_dict = {}
    right_dict = {}

    pattern = re.compile(r"rect-(PR_\d{8}_\d{6})_\d{3}_(L|R)C16\.jpg")

    for f in files:
        match = pattern.match(f)
        if not match:
            continue
        base_key, side = match.groups()
        if side == 'L':
            left_dict[base_key] = f
        else:
            right_dict[base_key] = f

    common_keys = sorted(set(left_dict.keys()) & set(right_dict.keys()))
    pairs = []

    for key in common_keys:
        path_left = os.path.join(rectifiedDataDir, left_dict[key])
        path_right = os.path.join(rectifiedDataDir, right_dict[key])
        pairs.append((key, path_left, path_right))

    return pairs

def ComputeDisparity(left_img, right_img):
    window_size = 5
    min_disp = 0
    num_disp = 16 * 6  # 必ず16の倍数
    stereo = cv.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=9,
        P1=8 * 3 * window_size**2,
        P2=32 * 3 * window_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )
    disparity = stereo.compute(left_img, right_img).astype(np.float32) / 16.0
    return disparity

def main():
    rectified_dir = './stereoRect'
    output_dir = './disparityMaps'
    os.makedirs(output_dir, exist_ok=True)

    pairs = ReadRectifiedImagePairs(rectified_dir)
    print(f"{len(pairs)} ペアの視差画像を生成します")

    for key, left_path, right_path in pairs:
        print(f"処理中: {key}")
        left_img = cv.imread(left_path, cv.IMREAD_GRAYSCALE)
        right_img = cv.imread(right_path, cv.IMREAD_GRAYSCALE)

        if left_img is None or right_img is None:
            print(f"スキップ：画像読み込み失敗 -> {key}")
            continue

        disparity = ComputeDisparity(left_img, right_img)

        # 正規化して可視化用に保存
        disp_vis = cv.normalize(disparity, None, 0, 255, cv.NORM_MINMAX)
        disp_vis = np.uint8(disp_vis)

        output_path = os.path.join(output_dir, f'disparity_{key}.png')
        cv.imwrite(output_path, disp_vis)

    print("完了しました。視差画像は ./disparityMaps に保存されました。")

if __name__ == '__main__':
    main()
