# -*- coding: utf-8 -*-
# ステレオキャリブレーションを行い、パラメータを保存するスクリプト

import cv2 as cv
import numpy as np
import os
import re
import sys
import shutil

def Main(folder_name):
    if not os.path.isdir(folder_name):
        print(f"[ERROR] 指定されたフォルダが存在しません: {folder_name}")
        return

    # OpenCVバージョンの取得と整形（例: cv4.10.x → cv410）
    cv_version = cv.__version__
    version_nums = re.findall(r'\d+', cv_version)
    cv_tag = 'cv' + ''.join(version_nums[:2])  # e.g., 'cv410'

    # 入力画像取得（検出成功したペアのみ）
    boardNx = 10
    boardNy = 7
    square_size = 24.0
    pattern_size = (boardNx, boardNy)

    left_images = {}
    right_images = {}
    all_files = sorted(os.listdir(folder_name))
    print("[INFO] 読み込んだファイル一覧:")
    for filename in all_files:
        print(f"  - {filename}")
        match = re.match(r"(PR_\d{8}_\d{6})_\d+_([LR]C16)\.(jpg|png)", filename)
        if match:
            key, camera, _ = match.groups()
            if camera == "LC16":
                left_images[key] = filename
            elif camera == "RC16":
                right_images[key] = filename

    imagesLeft, imagesRight = [], []
    filenamesLeft, filenamesRight = [], []
    objectPointsList = []
    cornersLeftList, cornersRightList = [], []
    print("[INFO] チェッカーボードのコーナーを検出中")
    objectPointsTemplate = GetChessboardObjectPoints(boardNx, boardNy) * square_size

    for key in sorted(set(left_images.keys()) & set(right_images.keys()))[:200]:
        fileLeft = left_images[key]
        fileRight = right_images[key]
        pathLeft = os.path.join(folder_name, fileLeft)
        pathRight = os.path.join(folder_name, fileRight)

        imgLeft = cv.imread(pathLeft, cv.IMREAD_GRAYSCALE)
        imgRight = cv.imread(pathRight, cv.IMREAD_GRAYSCALE)
        if imgLeft is None or imgRight is None:
            continue

        foundLeft, cornersLeft = cv.findChessboardCorners(imgLeft, pattern_size, None)
        foundRight, cornersRight = cv.findChessboardCorners(imgRight, pattern_size, None)

        if foundLeft and foundRight:
            corners2Left = cv.cornerSubPix(imgLeft, cornersLeft, (11, 11), (-1, -1), (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            corners2Right = cv.cornerSubPix(imgRight, cornersRight, (11, 11), (-1, -1), (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            imagesLeft.append(imgLeft)
            imagesRight.append(imgRight)
            filenamesLeft.append(fileLeft)
            filenamesRight.append(fileRight)
            cornersLeftList.append(corners2Left)
            cornersRightList.append(corners2Right)
            objectPointsList.append(objectPointsTemplate)

    num_pairs = len(filenamesLeft)

    # 保存先ディレクトリ構成
    result_root = './calibResult'
    result_dir = os.path.join(result_root, f'calibResult_{cv_tag}_{num_pairs}')
    os.makedirs(result_dir, exist_ok=True)

    param_path = os.path.join(result_dir, f'stereoCalib_{cv_tag}_{num_pairs}Pairs.npz')
    log_path = os.path.join(result_dir, f'calibLog_{cv_tag}_{num_pairs}Pairs.txt')
    image_dir = os.path.join(result_dir, f'stereoImage_{cv_tag}_{num_pairs}Pairs')
    os.makedirs(image_dir, exist_ok=True)

    imageSize = imagesLeft[0].shape[::-1]
    print("[INFO] カメラパラメータを計算中")
    KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F = RunStereoCalibration(
        objectPointsList, cornersLeftList, cornersRightList, imageSize)

    avgErr = CheckCalibrationQuality(
        boardNx, boardNy, cornersLeftList, cornersRightList,
        KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, F)

    # 結果保存
    np.savez_compressed(param_path,
                        KKLeft=KKLeft, distCoeffsLeft=distCoeffsLeft,
                        KKRight=KKRight, distCoeffsRight=distCoeffsRight,
                        R=R, T=T, E=E, F=F)
    print(f"[INFO] カメラパラメータを '{param_path}' に保存しました。")

    # ログ保存
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"=== Stereo Calibration Log: {folder_name} ===\n")
        f.write(f"使用画像ペア数: {num_pairs}\n")
        for l, r in zip(filenamesLeft, filenamesRight):
            f.write(f"  - {l} / {r}\n")

        f.write(f"\n[avgErr]: {avgErr:.6f}\n")
        def write_matrix(name, mat):
            f.write(f"\n[{name}]:\n{np.array2string(mat, precision=5, separator=', ')}\n")

        write_matrix("KKLeft", KKLeft)
        write_matrix("distCoeffsLeft", distCoeffsLeft)
        write_matrix("KKRight", KKRight)
        write_matrix("distCoeffsRight", distCoeffsRight)
        write_matrix("R", R)
        write_matrix("T", T)
        write_matrix("E", E)
        write_matrix("F", F)

    print(f"[INFO] ログを '{log_path}' に保存しました。")

    # 使用画像をコピー
    for f in filenamesLeft + filenamesRight:
        src = os.path.join(folder_name, f)
        dst = os.path.join(image_dir, f)
        shutil.copy2(src, dst)

    print(f"[INFO] 使用画像を '{image_dir}' にコピーしました。")



def GetChessboardObjectPoints(boardNx, boardNy):
    objectPoints = []
    for ny in range(boardNy):
        for nx in range(boardNx):
            objectPoints.append([ny, nx, 0])
    return np.float32(objectPoints)

def RunStereoCalibration(objectPoints, cornersLeft, cornersRight, imageSize):
    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-5)
    res = cv.stereoCalibrate(
        objectPoints, cornersLeft, cornersRight,
        None, None, None, None,
        imageSize, criteria=criteria, flags=0)
    err, KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F = res
    print('err = %r' % err)
    return KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F

def CheckCalibrationQuality(boardNx, boardNy,
                            cornersLeftList, cornersRightList,
                            KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, F):
    N = boardNx * boardNy
    avgErr = 0.0
    for cornersLeft, cornersRight in zip(cornersLeftList, cornersRightList):
        cornersLeft = cv.undistortPoints(cornersLeft, KKLeft, distCoeffsLeft, None, KKLeft)
        cornersRight = cv.undistortPoints(cornersRight, KKRight, distCoeffsRight, None, KKRight)
        epilinesForPointsLeft = cv.computeCorrespondEpilines(cornersLeft, 1, F)
        epilinesForPointsRight = cv.computeCorrespondEpilines(cornersRight, 2, F)
        for i in range(N):
            xl = cornersLeft[i][0][0]
            yl = cornersLeft[i][0][1]
            al = epilinesForPointsLeft[i][0][0]
            bl = epilinesForPointsLeft[i][0][1]
            cl = epilinesForPointsLeft[i][0][2]
            xr = cornersRight[i][0][0]
            yr = cornersRight[i][0][1]
            ar = epilinesForPointsRight[i][0][0]
            br = epilinesForPointsRight[i][0][1]
            cr = epilinesForPointsRight[i][0][2]
            err = abs(ar * xl + br * yl + cr) + abs(al * xr + bl * yr + cl)
            avgErr += err
    avgErr = avgErr / (len(cornersLeftList) * N)
    print('avgErr = %r' % avgErr)
    return avgErr


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python stereoCalibration.py <画像フォルダ名>")
        sys.exit(1)
    Main(sys.argv[1])
