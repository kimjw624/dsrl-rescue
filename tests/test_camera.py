"""Markers and calibration on drawn pictures (ros2/dsrl_rescue_camera, the part without ROS)."""
from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV without ArUco", allow_module_level=True)
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "ros2" / "dsrl_rescue_camera"), str(Path(__file__).resolve().parent)]
from dsrl_rescue_camera import draw, vision as v  # noqa: E402

TRUE = v.Camera(v.FULL, np.array([[1338.0, 0, 832], [0, 1341.0, 602], [0, 0, 1]]), np.array([0.18, -0.45, 0.001, -0.0015, 0.0]))


def test_distance_of_a_marker():
    st, f = draw.Studio(TRUE), v.Finder()
    for d in (1.0, 2.0, 3.0, 4.0):
        for a, turned in ((-0.4, 0.2), (0.0, 0.7), (0.4, -0.2)):
            c = d * np.array([np.sin(a), 0.03, np.cos(a)]) / np.hypot(1, 0.03)
            s = v.see(st.picture([draw.marker_sheet(5, 0.16, c, a + turned)]), f, TRUE, 0.16)
            assert [x.id for x in s] == [5]
            assert abs(s[0].distance - d) < 0.015 * d and np.linalg.norm(s[0].p[:2] - c[:2]) < 0.01 * d


def test_half_picture_gives_the_same_place():
    im = draw.Studio(TRUE).picture([draw.marker_sheet(1, 0.16, (0.4, -0.2, 2.0), 0.3)]); f = v.Finder()
    a, b = v.see(im, f, TRUE, 0.16)[0].p, v.see(cv2.resize(im, (820, 616), interpolation=cv2.INTER_AREA), f, TRUE, 0.16)[0].p
    assert np.linalg.norm(a - b) < 0.03


def test_calibration_finds_the_camera_and_survives_blurred_pictures(tmp_path):
    st, f, rng, col = draw.Studio(TRUE), v.Finder(), np.random.default_rng(2), v.Collector(v.FULL)
    for k in range(400):
        z = rng.uniform(0.35, 1.0); r = rng.uniform(-1, 1, 5)
        b = v.Board.find(st.picture([draw.board_sheet(0.036, (0.45 * r[0] * z, 0.32 * r[1] * z, z), 0.7 * r[2], 0.7 * r[3], 0.3 * r[4])]), f)
        if b and col.offer(*b) and col.done:
            break
    assert col.done
    ids, px = col.views[3]; col.views[3] = (ids, px + rng.normal(0, 6, px.shape))              # one bad picture
    r = v.calibrate(col.views, v.FULL)
    assert abs(r.camera.K[0, 0] - 1338) < 5 and abs(r.camera.K[0, 2] - 832) < 5 and abs(r.camera.K[1, 2] - 602) < 5
    assert r.dropped >= 1 and r.check < 0.3
    r.camera.save(tmp_path / "c.yaml"); assert np.allclose(v.Camera.load(tmp_path / "c.yaml").K, r.camera.K, atol=1e-5)


def test_picture_formats():
    g = np.random.default_rng(0).integers(0, 255, (6, 8), dtype=np.uint8); pad = lambda a: np.hstack([a, np.zeros((6, 4), np.uint8)])
    yuyv = np.full((6, 16), 128, np.uint8); yuyv[:, 0::2] = g; uyvy = np.full((6, 16), 128, np.uint8); uyvy[:, 1::2] = g
    for a, e in ((g, "mono8"), (yuyv, "yuv422_yuy2"), (uyvy, "yuv422"), (np.repeat(g, 3, 1), "bgr8"), (np.repeat(g, 4, 1), "bgra8")):
        assert np.array_equal(v.to_gray(pad(a).tobytes(), 8, 6, a.shape[1] + 4, e), g), e
    with pytest.raises(ValueError):
        v.to_gray(g.tobytes(), 8, 6, 8, "bayer")


def test_reading_the_camera():
    import time
    from dsrl_rescue_camera.pi_camera import PiCamera
    from fake_libcamera import Library
    for formats in (("YUV420", "YUYV"), ("YUYV",)):
        lib = Library(formats); c = PiCamera((820, 616), 15.0, lib=lib); values = []
        for k in range(12):
            g, age = c.newest()
            assert g.shape == (616, 820) and g.min() == g.max() and 0.015 < age < 0.2     # one picture, none of the padding, its true age
            values.append(int(g[0, 0]))
            if k == 5:
                time.sleep(0.15)                                                          # a slow reader gets the newest, not the oldest
        assert c.format == formats[0] and values == sorted(set(values)) and c.skipped >= 2 and c.whole_view
        assert lib.settings == {"FrameDurationLimits": (66666, 66666), "AeEnable": True}; c.close(); c.close()
    lib = Library(width_cut=1280); c = PiCamera((820, 616), exposure_us=4000, gain=2, lib=lib); c.newest()
    assert not c.whole_view and lib.settings["ExposureTime"] == 4000 and lib.settings["AeEnable"] is False; c.close()
    c = PiCamera((820, 616), lib=Library(die_after=2)); c.newest()
    with pytest.raises(RuntimeError, match="no picture"):
        for _ in range(4):
            c.newest(0.3)
    c.close()
    with pytest.raises(RuntimeError, match="does not offer"):
        PiCamera((820, 616), lib=Library(("NV21",)))


def test_colour_pictures():
    from dsrl_rescue_camera.pi_camera import PiCamera
    from fake_libcamera import Library
    for formats in (("YUV420",), ("YUYV",)):
        c = PiCamera((820, 616), lib=Library(formats, chroma=(100, 220)), colour=True, colour_gains=(1.8, 1.4))
        g, age = c.newest(); assert g.shape == (616, 820, 3) and np.ptp(g.reshape(-1, 3), axis=0).max() <= 1 and 0.015 < age < 0.3
        assert g[0, 0, 2] > 100 > g[0, 0, 0] and c.cam is not None; c.close()                       # red, everywhere the same


def test_distance_from_colour():
    from draw_pillar import Scene
    from dsrl_rescue_camera import colour
    rng = np.random.default_rng(0); S = Scene(TRUE, v.FULL)
    for d, at in ((1.5, 0.2), (3.0, -0.3), (5.0, 0.35)):
        q = colour.find(S.picture([(d, at, 0.4, -0.8, 0.5)], rng), TRUE, 0.4)
        assert len(q) == 1 and q[0].whole and abs(q[0].distance - d) < 0.03 * d
        assert np.linalg.norm(q[0].p - d * np.array([np.cos(at), np.sin(at)])) < 0.03 * d
    cut = colour.find(S.picture([(2.0, 0.55, 0.4, -0.8, 0.5)], rng), TRUE, 0.4)                      # half outside the picture: seen, but marked
    assert len(cut) == 1 and not cut[0].whole
