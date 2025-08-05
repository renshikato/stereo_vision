import cv2 as cv
import numpy as np
import open3d as o3d
import os

# パス設定
disparity_path = "./disparityMaps/disparity_PR_20250328_020105.png"
left_image_path = "./stereoRect/rect-PR_20250328_020105_950_LC16.jpg"
q_matrix_path = "./stereoRect/stereoRect.npz"

# データ読み込み
disparity = cv.imread(disparity_path, cv.IMREAD_UNCHANGED).astype(np.float32)
left_image = cv.imread(left_image_path)
if left_image is None or disparity is None:
    raise FileNotFoundError("画像の読み込みに失敗しました。")

# Q行列の読み込み
data = np.load(q_matrix_path)
Q = data["Q"]

# 3Dに復元（奥行き情報含むマップ）
points_3d = cv.reprojectImageTo3D(disparity, Q)

# 有効な視差点のみ抽出（視差が正のもののみ）
mask = disparity > 0
points = points_3d[mask]
colors = left_image[mask]

# Open3D用に変換
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

# 表示
o3d.visualization.draw_geometries([pcd])
