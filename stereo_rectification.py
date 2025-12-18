#!/usr/bin/python
# -*- coding: utf-8 -*-

import cv2 as cv
import numpy as np
from os import path
import os
import re

def Main():
    # ステレオキャリブレーション結果を読み込みます。
    KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F = LoadParams()

    # ステレオキャリブレーション済みのカメラで取得した画像を読み込みます。
    # ここではステレオキャリブレーションに用いた画像を用いていますが、本来その必要はありません。
    imagesLeft, imagesRight, filenamesLeft, filenamesRight = ReadImages()
    imageSize = imagesLeft[0].shape[::-1]

    # ステレオ平行化を行います。
    imagesRectifiedLeft, imagesRectifiedRight, Q, validPixROIl, validPixROIr = StereoRectify(imagesLeft, imagesRight, imageSize, KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T)

    # 描画してみます。
    CheckRectifiedImages(filenamesLeft, filenamesRight, imageSize, imagesLeft, imagesRight, imagesRectifiedLeft, imagesRectifiedRight)

    # 次のステップのためにステレオ平行化を行った画像を保存しておきます。
    SaveRectifiedImages(filenamesLeft, filenamesRight, imagesRectifiedLeft, imagesRectifiedRight, Q, validPixROIl, validPixROIr)


def LoadParams(filepath='results_from_stereoData01.npz'):
    with np.load(filepath) as data:
        KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F = [data[i] for i in ('KKLeft', 'distCoeffsLeft', 'KKRight', 'distCoeffsRight', 'R', 'T', 'E', 'F')]
    return KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T, E, F


def ReadImages(stereoDataDir='./capturedData'):
    imagesLeft = []
    imagesRight = []
    filenamesLeft = []
    filenamesRight = []

    all_files = sorted(os.listdir(stereoDataDir))
    left_images = {}
    right_images = {}

    # PR_20250328_020105_950_LC16.jpg → キーは PR_20250328_020105
    pattern = re.compile(r"^(PR_\d{8}_\d{6})_\d{3}_(L|R)C16\.jpg$", re.IGNORECASE)

    for file in all_files:
        match = pattern.match(file)
        if not match:
            continue
        base_time, side = match.groups()
        full_path = os.path.join(stereoDataDir, file)
        if side == "L":
            left_images[base_time] = full_path
        else:
            right_images[base_time] = full_path

    # 共通の時刻をキーにペアを作る
    common_keys = sorted(set(left_images.keys()) & set(right_images.keys()))
    if not common_keys:
        raise RuntimeError("LC16/RC16のペア画像が見つかりませんでした。")

    for key in common_keys:
        imgL = cv.imread(left_images[key], cv.IMREAD_GRAYSCALE)
        imgR = cv.imread(right_images[key], cv.IMREAD_GRAYSCALE)
        if imgL is not None and imgR is not None:
            imagesLeft.append(imgL)
            imagesRight.append(imgR)
            filenamesLeft.append(os.path.basename(left_images[key]))
            filenamesRight.append(os.path.basename(right_images[key]))

    return imagesLeft, imagesRight, filenamesLeft, filenamesRight


def StereoRectify(imagesLeft, imagesRight, imageSize, KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, R, T):
    Rl, Rr, Pl, Pr, Q, validPixROIl, validPixROIr = cv.stereoRectify(KKLeft, distCoeffsLeft, KKRight, distCoeffsRight, imageSize, R, T, alpha=1, flags=0)
    mapXLeft, mapYLeft = cv.initUndistortRectifyMap(KKLeft, distCoeffsLeft, Rl, Pl, imageSize, cv.CV_32FC1)  # 歪み補正マップの作成
    mapXRight, mapYRight = cv.initUndistortRectifyMap(KKRight, distCoeffsRight, Rr, Pr, imageSize, cv.CV_32FC1)
    imagesRectifiedLeft = []  # ステレオ平行化済み画像を格納するリスト
    imagesRectifiedRight = []
    for imageLeft in imagesLeft:
        imageRectifiedLeft = cv.remap(imageLeft, mapXLeft, mapYLeft, cv.INTER_LINEAR)  # 画像歪みを補正
        imagesRectifiedLeft.append(imageRectifiedLeft)
    for imageRight in imagesRight:
        imageRectifiedRight = cv.remap(imageRight, mapXRight, mapYRight, cv.INTER_LINEAR)
        imagesRectifiedRight.append(imageRectifiedRight)
    return imagesRectifiedLeft, imagesRectifiedRight, Q, validPixROIl, validPixROIr


def CheckRectifiedImages(filenamesLeft, filenamesRight, imageSize, imagesLeft, imagesRight, imagesRectifiedLeft, imagesRectifiedRight):
    for filenameLeft, filenameRight, imageLeft, imageRight, imageRectifiedLeft, imageRectifiedRight in zip(
            filenamesLeft, filenamesRight, imagesLeft, imagesRight, imagesRectifiedLeft, imagesRectifiedRight):
        h = imageSize[1]
        w = imageSize[0]
        imageLR = np.zeros((h, 2 * w, 3), dtype=np.uint8)
        imageRectifiedLR = np.zeros((h, 2 * w, 3), dtype=np.uint8)
        imageLR[:, :w, :] = cv.cvtColor(imageLeft, cv.COLOR_GRAY2RGB)
        imageLR[:, w:, :] = cv.cvtColor(imageRight, cv.COLOR_GRAY2RGB)
        imageRectifiedLR[:, :w, :] = cv.cvtColor(imageRectifiedLeft, cv.COLOR_GRAY2RGB)
        imageRectifiedLR[:, w:, :] = cv.cvtColor(imageRectifiedRight, cv.COLOR_GRAY2RGB)
        for i in range(5, h, 20):
            cv.line(imageLR, (0, i), (2 * w, i), (0, 255, 0));
            cv.line(imageRectifiedLR, (0, i), (2 * w, i), (0, 255, 0));
        imageLR_re = cv.resize(imageLR, (1280, 360))
        imageRectifiedLR_re = cv.resize(imageRectifiedLR, (1280, 360))
        cv.imshow(filenameLeft + '-' + filenameRight, imageLR_re)
        cv.imshow(filenameLeft + '-' + filenameRight + '-rectified', imageRectifiedLR_re)
        cv.waitKey(0)
        cv.destroyAllWindows()


# stereoRect.npzファイルに'Q','validPixROIl','validPixROIr'を保存
# ステレオ平行化済み画像も'rect-filename'として左右それぞれ保存
def SaveRectifiedImages(filenamesLeft, filenamesRight, imagesRectifiedLeft, imagesRectifiedRight, Q, validPixROIl, validPixROIr):
    # 出力先フォルダを作成
    output_dir = './stereoRect01'
    os.makedirs(output_dir, exist_ok=True)

    # Q行列などの保存
    np.savez_compressed(os.path.join(output_dir, 'stereoRect.npz'), Q=Q, validPixROIl=validPixROIl, validPixROIr=validPixROIr)

    # 画像の保存
    for filenameLeft, filenameRight, imageRectifiedLeft, imageRectifiedRight in zip(
            filenamesLeft, filenamesRight, imagesRectifiedLeft, imagesRectifiedRight):
        cv.imwrite(os.path.join(output_dir, 'rect-' + filenameLeft), imageRectifiedLeft)
        cv.imwrite(os.path.join(output_dir, 'rect-' + filenameRight), imageRectifiedRight)


if __name__ == '__main__':
    Main()