#!/usr/bin/env python3
"""PDF sheets for the camera, in exact size (docs/print/ has them ready made):

  python3 scripts/print_sheets.py                              calibration board and markers of 160 mm, both A4
  python3 scripts/print_sheets.py --marker 220 --paper A3      larger markers (A3 up to 220 mm, A2 up to 310 mm)

Print at 100 % ("actual size", no "fit to page"), then measure the black square with a ruler: that number goes into marker:=."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "ros2" / "dsrl_rescue_camera"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dsrl_rescue_camera.vision import DICT, Board  # noqa: E402

PAPER = {"A4": (210, 297), "A3": (297, 420), "A2": (420, 594)}
MM = 72 / 25.4


def bits(i: int) -> np.ndarray:
    """(6, 6) True where black, from the marker's own dictionary, black border included"""
    f = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    return f(cv2.aruco.getPredefinedDictionary(DICT), i, 60)[5::10, 5::10] < 128


class Page:
    """black rectangles and text, in mm from the top left"""

    def __init__(self, w, h) -> None:
        self.w, self.h, self.s = w, h, ["0 g"]

    def box(self, x, y, w, h) -> None:
        self.s.append(f"{x * MM:.4f} {(self.h - y - h) * MM:.4f} {w * MM:.4f} {h * MM:.4f} re f")

    def marker(self, i, x, y, side) -> None:
        c = side / 6
        for r, row in enumerate(bits(i)):                             # one box per run of black cells: no hairlines between cells
            k = 0
            while k < 6:
                if row[k]:
                    e = k
                    while e < 6 and row[e]:
                        e += 1
                    self.box(x + k * c, y + r * c, (e - k) * c, c + (0.02 if r < 5 else 0)); k = e
                k += 1

    def text(self, x, y, size, t) -> None:
        t = t.replace("(", "\\(").replace(")", "\\)"); self.s.append(f"BT /F {size} Tf {x * MM:.2f} {(self.h - y) * MM:.2f} Td ({t}) Tj ET")


def save(path: Path, pages) -> None:
    n = len(pages); o = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Count {n} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] >>", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, p in enumerate(pages):
        s = "\n".join(p.s)
        o += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {p.w * MM:.3f} {p.h * MM:.3f}] /Resources << /Font << /F 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>", f"<< /Length {len(s)} >>\nstream\n{s}\nendstream"]
    b, at = b"%PDF-1.4\n", []
    for i, x in enumerate(o):
        at.append(len(b)); b += f"{i + 1} 0 obj\n{x}\nendobj\n".encode()
    k = len(b); b += f"xref\n0 {len(o) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{a:010d} 00000 n \n".encode() for a in at)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b + f"trailer << /Size {len(o) + 1} /Root 1 0 R >>\nstartxref\n{k}\n%%EOF\n".encode()); print(path)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--marker", type=float, default=160, help="side of the black square [mm]"); a.add_argument("--paper", choices=PAPER, default="A4")
    a.add_argument("--ids", type=int, nargs="+", default=list(range(8))); a.add_argument("--out", type=Path, default=ROOT / "docs" / "print"); o = a.parse_args()
    w, h = PAPER[o.paper]
    if o.marker * 8 / 6 > w + 0.05 * o.marker:
        raise SystemExit(f"{o.marker:g} mm needs a white border of {o.marker / 6:.0f} mm on every side: too large for {o.paper}")
    if max(o.ids) >= Board.FIRST:
        raise SystemExit(f"numbers from {Board.FIRST} on belong to the calibration board")
    P = []
    for i in o.ids:
        p = Page(w, h); p.marker(i, (w - o.marker) / 2, (h - o.marker) / 2 - 10, o.marker); p.text(25, h - 16, 10, f"marker {i}  -  the black square must measure {o.marker:g} mm: print at 100 %.  Keep the white border."); P.append(p)
    save(o.out / f"markers_{o.marker:g}mm_{o.paper}.pdf", P)
    W, H = PAPER["A4"][::-1]; q = 36.0; x0, y0 = (W - 7 * q) / 2, (H - 5 * q) / 2 - 3; p = Page(W, H)
    for r in range(Board.ROWS):
        for c in range(Board.COLS):
            if (c, r) in Board.white:
                k = q * Board.SHARE; p.marker(Board.FIRST + Board.white.index((c, r)), x0 + c * q + (q - k) / 2, y0 + r * q + (q - k) / 2, k)
            else:
                p.box(x0 + c * q, y0 + r * q, q, q)
    p.text(x0, H - 6, 9, "calibration board  -  tape it flat on something stiff (cardboard, a clipboard). Its size does not matter, flatness does.")
    save(o.out / "calibration_board_A4.pdf", [p])


if __name__ == "__main__":
    main()
