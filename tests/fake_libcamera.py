"""Stands in for Ubuntu's libcamera 0.2 Python module: the part of its interface that pi_camera.py uses, with moving test pictures in shared memory."""
import os
import tempfile
import threading
import time
from types import SimpleNamespace as N


class _Str(str):
    pass


class Library:
    def __init__(self, formats=("YUV420", "YUYV"), width_cut=3280, rate=30.0, die_after=None, pad=24, chroma=(128, 128)) -> None:
        self.formats_, self.cut, self.rate, self.die, self.pad = formats, width_cut, rate, die_after, pad; self.chroma = chroma
        self.done, self.lock, self.fd, self.k, self.running, self.queue, self.settings = [], threading.Lock(), os.eventfd(0, os.EFD_NONBLOCK), 0, False, [], None
        ids = {n: N(name=n) for n in ("FrameDurationLimits", "AeEnable", "ExposureTime", "AnalogueGain", "AwbEnable", "ColourGains", "SensorTimestamp", "ScalerCrop")}
        ids = {n: _Id(n) for n in ids}; self.controls = N(**ids)
        self.StreamRole = N(VideoRecording=1); self.Request = N(Status=N(Complete="ok")); self.CameraConfiguration = N(Status=N(Invalid="invalid"))
        self.PixelFormat, self.Size = _Str, lambda w, h: N(width=w, height=h)
        self.cam = N(id="/base/soc/i2c0mux/i2c@1/imx219@10", acquire=lambda: None, release=lambda: None, configure=lambda c: None, start=self.start, stop=self.stop,
                     generate_configuration=self.config, create_request=self.request, queue_request=self.enqueue)
        self.CameraManager = N(singleton=lambda: N(cameras=[self.cam], event_fd=self.fd, get_ready_requests=self.ready))
        self.FrameBufferAllocator = lambda cam: N(allocate=self.allocate, buffers=lambda s: self.bufs)

    def config(self, roles):
        s = N(pixel_format=None, size=None, buffer_count=0, stride=0, stream="stream")

        def validate():
            if s.pixel_format not in self.formats_:
                s.pixel_format = _Str("XRGB8888"); return "adjusted"
            self.bpp = 1 if s.pixel_format == "YUV420" else 2; s.stride = s.size.width * self.bpp + self.pad; self.s = s
            return "valid"
        return N(at=lambda i: s, validate=validate)

    def allocate(self, stream):
        n = self.s.stride * self.s.size.height * 3 // 2; self.bufs, self.files = [], []
        for _ in range(4):
            f = tempfile.TemporaryFile(); self.files.append(f); fd = f.fileno(); os.ftruncate(fd, n); self.bufs.append(N(metadata=N(timestamp=0), planes=[
                N(fd=fd, offset=o * a // 4, length=a // (1 if o == 0 else 4)) for a in [self.s.stride * self.s.size.height] for o in ((0, 4, 5) if self.bpp == 1 else (0,))]))
        return 4

    def request(self, cookie):
        r = N(cookie=cookie, status=None, buffers={}, metadata={}); r.add_buffer = lambda s, b: r.buffers.update({s: b}); r.reuse = lambda: r.metadata.clear(); return r

    def enqueue(self, r):
        assert r not in self.queue; self.queue.append(r)

    def start(self, k):
        self.settings = {i.name: v for i, v in k.items()}; self.running = True; self.t = threading.Thread(target=self.loop, daemon=True); self.t.start()

    def stop(self):
        self.running = False; self.t.join()

    def loop(self):
        while self.running and self.k != self.die:
            time.sleep(1 / self.rate)
            if self.queue:
                r = self.queue.pop(0); shot = time.clock_gettime_ns(time.CLOCK_BOOTTIME) - 20_000_000; self.k += 1
                y, (u, v), w, h = self.k % 200, self.chroma, self.s.size.width, self.s.size.height; end = b"\xff" * self.pad
                rows = (bytes([y, u, y, v]) * (w // 2) + end) * h if self.bpp == 2 else (bytes([y]) * w + end) * h + b"".join((bytes([c]) * (w // 2) + end[:self.pad // 2]) * (h // 2) for c in (u, v))
                os.pwrite(next(iter(r.buffers.values())).planes[0].fd, rows, 0)
                r.status = "ok"; r.metadata = {self.controls.SensorTimestamp: shot, self.controls.ScalerCrop: N(width=self.cut)}
                with self.lock:
                    self.done.append(r)
                os.eventfd_write(self.fd, 1)

    def ready(self):
        try:
            os.eventfd_read(self.fd)
        except BlockingIOError:
            return []
        with self.lock:
            d, self.done = self.done, []
        return d


class _Id:
    def __init__(self, name) -> None:
        self.name = name
