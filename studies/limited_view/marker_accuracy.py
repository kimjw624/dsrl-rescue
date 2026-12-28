
"""How well an ArUco marker gives its distance with the Raspberry Pi camera v2 (IMX219, 62.2 deg, full view 1640 x 1232). Drawn images, not photos:
lens blur, motion blur, noise, weak contrast, random place in the picture, marker turned away by 0 / 45 / 60 deg.

    python3 studies/limited_view/marker_accuracy.py 40 studies/limited_view/marker_accuracy.json"""
import sys, json, time, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); W0, H0, HF = 1640, 1232, np.radians(62.2)
def detector():
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; return cv2.aruco.ArucoDetector(D, p)
def picture(rng, size, dist, turn, blur, half):
    """small picture around the marker; returns it, the camera matrix and the true centre"""
    W = W0 // (2 if half else 1); f = W / 2 / np.tan(HF / 2)
    b = np.radians(rng.uniform(-24, 24)); e = np.radians(rng.uniform(-12, 12)); c = dist * np.array([np.sin(b) * np.cos(e), np.sin(e), np.cos(b) * np.cos(e)])
    a = np.radians(turn) * rng.choice([-1, 1]) + b; roll = np.radians(rng.uniform(-8, 8)); tilt = np.radians(rng.uniform(-10, 10))
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    R = Ry @ Rx @ Rz; m = 0.5 * size * (8 / 6)                                          # white border of one cell round the 6 x 6 cells
    P = (R @ (np.array([[-m, -m, 0], [m, -m, 0], [m, m, 0], [-m, m, 0]], float)).T).T + c; uv = P[:, :2] / P[:, 2:] * f
    px = f * size / dist; SS = 6 if px < 70 else 4 if px < 160 else 2                 # finer drawing for small markers
    lo = np.floor(uv.min(0) - 25); wh = (np.ceil(uv.max(0) + 25) - lo).astype(int)
    tex = np.full((8 * 40, 8 * 40), 255, np.uint8); i = int(rng.integers(50)); tex[40:280, 40:280] = cv2.aruco.generateImageMarker(D, i, 240, borderBits=1)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [320, 0], [320, 320], [0, 320]]) - 0.5, np.float32((uv - lo) * SS + SS * 0.5 - 0.5))
    bg = cv2.resize(rng.integers(60, 190, (max(wh[1] // 8, 2), max(wh[0] // 8, 2)), dtype=np.uint8), tuple(int(x) for x in wh * SS), interpolation=cv2.INTER_CUBIC)
    big = bg.copy(); cv2.warpPerspective(40 + (tex * 0.55).astype(np.uint8), H, tuple(int(x) for x in wh * SS), dst=big, flags=cv2.INTER_AREA if dist > 4 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    s = 1.0 if half else 0.8; k = big
    L = blur * (0.5 if half else 1.0) * SS
    if L >= 2:
        q = np.zeros((int(L) | 1,) * 2, np.float32); q[q.shape[0] // 2] = 1; q = cv2.warpAffine(q, cv2.getRotationMatrix2D((q.shape[0] // 2,) * 2, rng.uniform(0, 180), 1), q.shape[::-1]); k = cv2.filter2D(k, -1, q / q.sum())
    k = cv2.GaussianBlur(k, (0, 0), 0.6 * SS); k = cv2.resize(k, tuple(int(x) for x in wh), interpolation=cv2.INTER_AREA)
    k = np.clip(k + rng.normal(0, 4, k.shape), 0, 255).astype(np.uint8)
    # real pixel coordinates: centre of pixel (0,0) of the crop is lo + 0.5 - 0.5
    return k, np.array([[f, 0, -lo[0]], [0, f, -lo[1]], [0, 0, 1.0]]), c, i
def case(a):
    size, dist, turn, blur, half, n = a; rng = np.random.default_rng(abs(hash((size, dist, turn, blur, half))) % 2**32); det = detector(); e = []
    o = np.float32([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * size / 2
    for _ in range(n):
        im, K, c, i = picture(rng, size, dist, turn, blur, half); co, ids, _r = det.detectMarkers(im)
        ok = [j for j in range(0 if ids is None else len(ids)) if int(np.ravel(ids[j])[0]) == i]
        if not ok: continue
        s, rv, tv = cv2.solvePnP(o, co[ok[0]].reshape(4, 2).astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE); t = tv.ravel()
        e.append((np.linalg.norm(t) - dist, np.linalg.norm(t / np.linalg.norm(t) - c / dist) * dist))
    e = np.array(e).reshape(-1, 2)
    return dict(size=size, dist=dist, turn=turn, blur=blur, half=half, found=len(e) / n, bias=float(e[:, 0].mean()) if len(e) else None, d95=float(np.quantile(np.abs(e[:, 0]), .95)) if len(e) > 5 else None, side95=float(np.quantile(e[:, 1], .95)) if len(e) > 5 else None)
if __name__ == "__main__":
    n = int(sys.argv[1]); J = [(s, float(d), t, b, h, n) for h in (False, True) for s in (0.2, 0.3, 0.4) for d in (1.5, 2, 3, 4, 6, 8, 10) for t in (0, 45, 60) for b in (3, 7)]
    t0 = time.time()
    with ProcessPoolExecutor(2) as p: R = list(p.map(case, J, chunksize=4))
    json.dump(R, open(sys.argv[2], "w")); print(f"{len(R)} cases x {n} in {time.time()-t0:.0f} s")
