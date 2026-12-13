"""make_demo_video 的純函式：座標換算與肺切面範圍（不需 ffmpeg、模型或 matplotlib）"""
import numpy as np

from scripts.make_demo_video import lung_range, world_to_idx


def test_world_to_idx_is_zyx_offset():
    origin = np.array([-166.0, -171.7, -340.0])
    z, y, x = world_to_idx(origin, (56.6, 86.3, -115.1))
    assert np.allclose([z, y, x], [224.9, 258.0, 222.6])


def test_lung_range_finds_air_inside_body_only():
    vol = np.full((40, 64, 64), -1000, np.float32)      # 身體外的空氣不算肺
    vol[:, 8:56, 8:56] = 40                              # 身體
    vol[10:30, 20:44, 16:30] = -850                      # 一側肺，只在 z 10..29
    top, bottom = lung_range(vol)
    assert (top, bottom) == (29, 10)
