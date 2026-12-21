"""The pill's pixels. Run: python tests/test_pill.py"""
import numpy as np

from voicely.app import PillArt

art = PillArt(1.0)
art.label("Listening")
green = (0.19, 0.82, 0.35)


def channels(frame):
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    return b, g, r


def ring_window(frame):
    """The square window around the ring, so counts only see the ring."""
    r = int((PillArt.R_OUT + PillArt.GLOW + 1.5) * art.s)
    cy = int(art.mid)
    return frame[cy - r:cy + r, art.dot_x - r:art.dot_x + r]


def lit(frame):
    """Pixels of the ring or its glow that actually show: visible alpha and real colour,
    not the near-neutral glass behind it."""
    b, g, r = channels(frame)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    return (frame[..., 3] > 25) & (chroma > 40)


quiet, loud = art.frame(1.0, 0.0, None), art.frame(1.0, 1.0, None)
assert quiet.shape == (art.fh, art.fw, 4) and quiet.dtype == np.uint8
assert quiet.flags.c_contiguous  # handed to SetBitmapBits as raw memory
assert (quiet[..., :3].astype(int) <= quiet[..., 3:].astype(int) + 1).all()  # premultiplied, or layered windows show halos
assert quiet[0, 0, 3] == 0  # corners stay transparent
glass = quiet[art.fh // 2 - 14, art.fw // 2, 3]
assert 120 < glass < 230  # the capsule is see-through, not solid

b, g, r = channels(ring_window(quiet))
solid = ring_window(quiet)[..., 3] > 200
assert ((b > 230) & (r < 120) & solid).sum() > 40  # recording: blue is on the ring
assert ((b > 230) & (r > 140) & (r - g > 20) & solid).sum() > 8  # and violet too: the colour runs around the circle
# quiet frame: the ring is visible in silence, that is the recording indicator (checked above)
assert lit(ring_window(loud)).sum() > 1.5 * lit(ring_window(quiet)).sum()  # the glow widens and brightens with the voice

assert (art.frame(1.0, 0.0, None) != art.frame(1.5, 0.0, None)).any()  # the gradient rotates

b, g, r = channels(ring_window(art.frame(1.0, 0.0, green)))
solid = ring_window(art.frame(1.0, 0.0, green))[..., 3] > 200
assert ((g - r > 40) & solid).sum() > 30  # with a status colour the ring is that colour, not a gradient
assert ((g - b > 40) & solid).sum() > 30

art.label("Microphone unavailable")  # the longest status: ring and text must stay inside the capsule
assert art.dot_x - 11 > art.m + art.h / 4

# the ring's colour must run smoothly around the circle: no seam between neighbouring points
big = PillArt(6.0)
big.label("Listening")
rc = (PillArt.R_OUT - PillArt.THICK / 2) * big.s
ang = np.arange(720) / 720 * 2 * np.pi
px = (big.dot_x + rc * np.cos(ang)).astype(int)
py = (int(big.mid) + rc * np.sin(ang)).astype(int)
for lvl in (0.0, 1.0):
    fr = big.frame(1.0, lvl, None)[py, px]
    a = fr[:, 3:4].astype(float)
    rgb = np.divide(fr[:, :3].astype(float), a, out=np.zeros_like(fr[:, :3], float), where=a > 0)
    step = np.abs(np.roll(rgb, -1, axis=0) - rgb).sum(1).max()
    assert step < 0.1, f"largest colour step {step:.3f}"

# the glow lives outside the ring: the centre stays glass, not colour
centre = big.frame(1.0, 1.0, None)[int(big.mid), big.dot_x, :3].astype(int)
assert centre.max() - centre.min() < 25, f"tinted centre, saturation {centre.max() - centre.min()}"
print("ok")
