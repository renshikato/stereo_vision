#!/usr/bin/python
# -*- coding: utf-8 -*-

import cv2 as cv
import numpy as np
from os import path
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import re
import os

def Main():
    # ステレオ平行化済みの画像を読み込みます。
    rectifiedImagesLeft, rectifiedImagesRight, filenamesLeft, filenamesRight = ReadRectifiedImages()

    # ステレオ平行化時に出力されたパラメータを読み込みます。
    Q, validPixROI = LoadStereoRectificationParameters()

    # 視差マップを作成します。
    # 注意: 片方のカメラ画像における点と対応する点を、もう片方のカメラ画像から探索するにあたり
    # numDisparities ピクセル分のずれの範囲内のみが探索対象となります。カメラに近い物体の視差は大きいため、
    # 近い物体の視差マップが必要な場合は値を大きくする必要があります。ただしその場合、遠くの物体の視差は得られなくなります。
    numDisparitiesList = [110, 220, 220, 220, 220, 110, 110, 220, 220, 220, 220, 220, 220, 220, 110, 110, 110, 110, 110, 110]
    disparityImages = ComputeDisparityImages(rectifiedImagesLeft, rectifiedImagesRight, numDisparitiesList)

    # 深さ情報を計算します。
    depthMaps = ComputeDepthMaps(disparityImages, Q)

    # 可視化してみます。
    CheckDepthMaps(filenamesLeft, rectifiedImagesLeft, validPixROI, disparityImages, depthMaps)

def ReadRectifiedImages(rectifiedDataDir = './stereoRect'):
    rectifiedImagesLeft = []
    rectifiedImagesRight = []
    filenamesLeft = []
    filenamesRight = []

    files = sorted(os.listdir(rectifiedDataDir))
    left_dict = {}
    right_dict = {}

    pattern = re.compile(r"rect-(PR_\d{8}_\d{6})_\d{3}_(L|R)C16\.jpg")

    for f in files:
        m = pattern.match(f)
        if not m:
            continue
        time_key, side = m.groups()
        if side == 'L':
            left_dict[time_key] = f
        else:
            right_dict[time_key] = f

    # 左右そろっているキーのみ使う
    keys = sorted(set(left_dict.keys()) & set(right_dict.keys()))
    for key in keys:
        pathL = os.path.join(rectifiedDataDir, left_dict[key])
        pathR = os.path.join(rectifiedDataDir, right_dict[key])
        imgL = cv.imread(pathL, cv.IMREAD_GRAYSCALE)
        imgR = cv.imread(pathR, cv.IMREAD_GRAYSCALE)
        if imgL is not None and imgR is not None:
            rectifiedImagesLeft.append(imgL)
            rectifiedImagesRight.append(imgR)
            filenamesLeft.append(left_dict[key])
            filenamesRight.append(right_dict[key])

    if not rectifiedImagesLeft:
        raise RuntimeError("平行化済み画像の読み込みに失敗しました。ファイル名やパスを確認してください。")

    return rectifiedImagesLeft, rectifiedImagesRight, filenamesLeft, filenamesRight

def LoadStereoRectificationParameters(filepath='./stereoRect/stereoRect.npz'):
    with np.load(filepath) as data:
        Q, validPixROIl, validPixROIr = [data[i] for i in ('Q', 'validPixROIl', 'validPixROIr')]
    a = max(validPixROIl[0], validPixROIr[0])
    b = max(validPixROIl[1], validPixROIr[1])
    c = min(validPixROIl[2], validPixROIr[2])
    d = min(validPixROIl[3], validPixROIr[3])
    validPixROI = np.array([a, b, c, d])
    return Q, validPixROI

def ComputeDisparityImages(rectifiedImagesLeft, rectifiedImagesRight, numDisparitiesList, windowSize=11):
    disparityImages = []
    for rectifiedImageLeft, rectifiedImageRight, numDisparities in zip(rectifiedImagesLeft, rectifiedImagesRight, numDisparitiesList):
        stereo = cv.StereoSGBM_create(
            numDisparities = numDisparities,
            blockSize = 16,
            P1 = 8 * 3 * windowSize**2,
            P2 = 32 * 3 * windowSize**2,
            disp12MaxDiff = 1,
            uniquenessRatio = 10,
            speckleWindowSize = 100,
            speckleRange = 32
        )
        # int では分解能が荒くなるため、ここでは float を用いています。
        disparity = stereo.compute(rectifiedImageLeft, rectifiedImageRight).astype(np.float32)
        cv.normalize(disparity, disparity, 0, 1.0, cv.NORM_MINMAX)
        disparityImages.append(disparity)
    return disparityImages

def ComputeDepthMaps(disparityImages, Q):
    return map(lambda disparityImage: cv.reprojectImageTo3D(disparityImage, Q), disparityImages)  # lambdaは無名関数'disparityImage:'を作成する

def CheckDepthMaps(filenamesLeft, rectifiedImagesLeft, validPixROI, disparityImages, depthMaps):
    a, b, c, d = validPixROI
    for filenameLeft, rectifiedImageLeft, disparityImage, depthMap in zip(
            filenamesLeft, rectifiedImagesLeft, disparityImages, depthMaps):
        # ステレオキャリブレーション結果
        rectifiedImageLeft_re = cv.resize(rectifiedImageLeft, (640,360))
        cv.imshow('rect-{}'.format(filenameLeft), rectifiedImageLeft_re[b:d, a:c])
        # 視差マップ
        disparityImage_re = cv.resize(disparityImage, (640, 360))
        cv.imshow('disparity-{}'.format(filenameLeft), disparityImage_re[b:d, a:c])
        # 奥行マップ (各ピクセルに対応する x, y, z 座標)
        xRangeNormalized = depthMap[b:d, a:c, 0].astype(np.int32)
        yRangeNormalized = depthMap[b:d, a:c, 1].astype(np.int32)
        zRangeNormalized = depthMap[b:d, a:c, 2].astype(np.int32)
        cv.normalize(xRangeNormalized, xRangeNormalized, 0, 255, cv.NORM_MINMAX)
        cv.normalize(yRangeNormalized, yRangeNormalized, 0, 255, cv.NORM_MINMAX)
        cv.normalize(zRangeNormalized, zRangeNormalized, 0, 255, cv.NORM_MINMAX)
        cv.imshow('xRange', xRangeNormalized.astype(np.uint8))
        cv.imshow('yRange', yRangeNormalized.astype(np.uint8))
        cv.imshow('zRange', zRangeNormalized.astype(np.uint8))
        cv.waitKey(0)
        # ポイントクラウドとして可視化
        fig = plt.figure()  # 図を作成
        ax = fig.add_subplot(111, projection='3d')  # 3Dのサブプロットオブジェクトを作成
        ax.set_xlabel('X')  # 軸ラベルを設定
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        points = depthMap[b:d, a:c].reshape(-1, 3)
        zRange = depthMap[b:d, a:c, 2]
        zMin = zRange.min()
        zMax = zRange.max()
        for i, (x, y, z) in enumerate(points):
            # すべて描画すると処理が重いため一部のみ描画しています。
            if i % 16 != 0:
                continue
            # 見やすさのため、z の値によって色を変えています。
            color = 1.0 - (z - zMin) / (zMax - zMin)
            # 見やすさのために正負を調整
            ax.scatter3D(-x, y, -z, s=20, c='green')  # 色はRGBで指定
        plt.show()  # 表示する
        cv.destroyAllWindows()

if __name__ == '__main__':
    Main()