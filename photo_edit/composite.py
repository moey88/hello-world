import sys, cv2, numpy as np
src, gen, out = sys.argv[1], sys.argv[2], sys.argv[3]   # gen = inpainted crop (any size)
X0, Y0, X1, Y1 = 160, 400, 1120, 720
img = cv2.imread(src); m = cv2.imread("mask.png", 0)
g = cv2.imread(gen)
if g.shape == img.shape: full = g          # already full-size (filled in two passes)
else:
    full = img.copy(); full[Y0:Y1, X0:X1] = cv2.resize(g, (X1-X0, Y1-Y0), interpolation=cv2.INTER_LANCZOS4)
# feather: alpha ramps 0 -> 1 over the 7px the mask was widened by, so it is fully opaque
# over the original objects (a wider inward feather lets the spit rod show through)
d = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
t = np.clip(d / 7.0, 0, 1); a = (t * t * (3 - 2 * t)).astype(np.float32)
a[m == 0] = 0; a = a[..., None]
res = (full*a + img*(1-a)).round().astype(np.uint8)
res[m == 0] = img[m == 0]
assert np.array_equal(res[m == 0], img[m == 0])
cv2.imwrite(out, res, [cv2.IMWRITE_JPEG_QUALITY, 95]); cv2.imwrite(out.replace(".jpg", ".png"), res)
cv2.imwrite(out.replace(".jpg", "_frontrow_zoom.jpg"), cv2.resize(res[380:720, 160:1120], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
print("pixels outside mask unchanged before JPEG encoding")
