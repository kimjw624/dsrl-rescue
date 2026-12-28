"""Pictures straight from the Raspberry Pi's camera, brightness only or in colour, through the camera library that scripts/build_libcamera.sh builds.

Neither camera_ros nor Ubuntu's own library gives pictures with a camera v2 on a Pi 4 (December 2026; why: scripts/build_libcamera.sh). Reading the
camera here also saves passing 4 MB pictures between programs, and gives the moment a picture was taken."""
from __future__ import annotations

import ctypes
import glob
import mmap
import os
import selectors
import sys
import threading
import time

import numpy as np

FORMATS = ("YUV420", "YUYV")                                             # the brightness is every byte of the first plane, or every second byte


def library():
    """the library in its own folder; it needs no settings of the system and does not disturb the one of ROS"""
    if "libcamera" in sys.modules:
        return sys.modules["libcamera"]
    root = os.environ.get("DSRL_LIBCAMERA") or os.path.expanduser("~/.local/share/dsrl_libcamera")
    site = glob.glob(f"{root}/lib/python{sys.version_info[0]}*/*-packages")
    if not site:
        raise RuntimeError(f"no camera library in {root}: run scripts/camera_setup.sh")
    for k in ("LIBCAMERA_IPA_MODULE_PATH", "LIBCAMERA_IPA_CONFIG_PATH", "LIBCAMERA_IPA_PROXY_PATH"):
        os.environ.pop(k, None)
    for n in ("libcamera-base.so", "libcamera.so"):                     # loaded first, so that the module below finds these and not others
        ctypes.CDLL(f"{root}/lib/{n}", mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, site[0])
    try:
        import libcamera
    finally:
        sys.path.remove(site[0])
    return libcamera


class PiCamera:
    """newest() waits for the next picture and returns (brightness, seconds since it was taken). Older pictures are skipped.
    colour: pictures with blue, green, red instead (as OpenCV wants them). colour_gains (red, blue): fixed, else the camera adjusts them by itself."""

    def __init__(self, size=(1640, 1232), rate=15.0, exposure_us=0, gain=4.0, lib=None, colour=False, colour_gains=None) -> None:
        self.lib = L = lib or library(); self.cm = L.CameraManager.singleton()
        found = self.cm.cameras
        if not found:
            raise RuntimeError("the camera library finds no camera: is another program using it, and are you in the group video (log out and in once)?")
        self.cam = next((c for c in found if "imx219" in c.id), found[0]); self.cam.acquire()
        for f in FORMATS:
            cfg = self.cam.generate_configuration([L.StreamRole.VideoRecording]); s = cfg.at(0)
            s.pixel_format, s.size, s.buffer_count = L.PixelFormat(f), L.Size(*size), 4
            if cfg.validate() != L.CameraConfiguration.Status.Invalid and str(s.pixel_format).startswith(f) and (s.size.width, s.size.height) == tuple(size):
                break
        else:
            raise RuntimeError(f"the camera does not offer {size[0]} x {size[1]} in {' or '.join(FORMATS)}")
        self.cam.configure(cfg)
        self.cfg, self.format, self.size, self.stride, self.stream = cfg, f, tuple(size), s.stride, s.stream
        self.alloc = L.FrameBufferAllocator(self.cam); self.alloc.allocate(self.stream)
        self.maps, self.requests = {}, []
        for i, b in enumerate(self.alloc.buffers(self.stream)):
            p = b.planes[0]; n = self.stride * size[1] * (3 if colour and f == "YUV420" else 2) // 2; page = p.offset // mmap.PAGESIZE * mmap.PAGESIZE
            m = mmap.mmap(p.fd, p.offset - page + n, mmap.MAP_SHARED, mmap.PROT_READ, offset=page)
            self.maps[i] = np.frombuffer(m, np.uint8, n, p.offset - page)
            if n > self.stride * size[1] and [(q.fd, q.offset) for q in b.planes[1:]] not in ([], [(p.fd, p.offset + self.stride * size[1] * k // 4) for k in (4, 5)]):
                raise RuntimeError(f"the colour planes are not where they are expected: {[(q.fd, q.offset, q.length) for q in b.planes]}, stride {self.stride}")
            r = self.cam.create_request(i); r.add_buffer(self.stream, b); self.requests.append(r)
        C, us = L.controls, int(1e6 / rate); k = {C.FrameDurationLimits: (us, us)}
        k |= {C.AeEnable: False, C.ExposureTime: int(exposure_us), C.AnalogueGain: float(gain)} if exposure_us else {C.AeEnable: True}
        if colour_gains:
            k |= {C.AwbEnable: False, C.ColourGains: tuple(float(g) for g in colour_gains)}
        self.colour = colour
        self.cam.start(k)
        for r in self.requests:
            self.cam.queue_request(r)
        self.sel = selectors.DefaultSelector(); self.sel.register(self.cm.event_fd, selectors.EVENT_READ)
        self.info, self.taken, self.skipped, self.closed, self.lock = {}, 0, 0, False, threading.Lock()

    def newest(self, timeout=3.0):
        end = time.monotonic() + timeout
        while True:
            if not self.sel.select(max(end - time.monotonic(), 0.0)):
                raise RuntimeError(f"no picture from the camera for {timeout:g} s")
            with self.lock:
                if self.closed:
                    raise RuntimeError("the camera is closed")
                done = [r for r in self.cm.get_ready_requests() if r.status == self.lib.Request.Status.Complete]
                if not done:
                    continue
                r = done[-1]; self.taken += len(done); self.skipped += len(done) - 1
                w, h = self.size; a = self.maps[r.cookie]; y = a[:self.stride * h].reshape(h, self.stride)
                if self.colour:
                    g = (np.concatenate([y[:, :w].ravel()] + [a[self.stride * h * k // 4:][:self.stride * h // 4].reshape(h // 2, -1)[:, :w // 2].ravel() for k in (4, 5)])
                         if self.format == "YUV420" else y[:, :2 * w].copy())
                else:
                    g = (y[:, :w] if self.format == "YUV420" else y[:, 0:2 * w:2]).copy()
                meta = {k.name: v for k, v in r.metadata.items()}; self.info = meta
                shot = meta.get("SensorTimestamp") or next(iter(r.buffers.values())).metadata.timestamp           # [ns] since the start of the computer
                age = time.clock_gettime(time.CLOCK_BOOTTIME) - 1e-9 * shot
                for q in done:
                    q.reuse(); self.cam.queue_request(q)
            if self.colour:
                import cv2
                g = cv2.cvtColor(g.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420) if self.format == "YUV420" else cv2.cvtColor(g.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
            return g, age

    @property
    def whole_view(self) -> bool:
        """False if the sensor was put into a mode that cuts the edges off"""
        c = self.info.get("ScalerCrop")
        return c is None or c.width >= 3200

    def close(self) -> None:
        with self.lock:
            if not self.closed:
                self.closed = True; self.cam.stop(); self.cam.release()


def main() -> None:
    """python3 -m dsrl_rescue_camera.pi_camera: 60 pictures, speed, and one of them in ~/dsrl_camera/first_picture.jpg"""
    import cv2

    from .vision import HOME
    c = PiCamera(); t, ages = time.monotonic(), []
    for _ in range(60):
        g, a = c.newest(5.0); ages.append(a)
    dt = time.monotonic() - t; i = c.info; c.close()
    HOME.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(HOME / "first_picture.jpg"), g)
    print(f"{c.format} {g.shape[1]} x {g.shape[0]}: {60 / dt:.1f} pictures/s, {1e3 * np.median(ages[10:]):.0f} ms after they were taken, {c.skipped} skipped; "
          f"exposure {i.get('ExposureTime', 0) / 1000:.1f} ms, gain {i.get('AnalogueGain', 0):.1f}, brightness {g.mean():.0f}; whole view: {'yes' if c.whole_view else 'NO'}")


if __name__ == "__main__":
    main()
