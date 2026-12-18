import sys, cv2, numpy as np
src, gen, out = sys.argv[1], sys.argv[2], sys.argv[3]   # gen = inpainted crop (any size)
X0, Y0, X1, Y1 = 160, 400, 1120, 720
img = cv2.imread(src); m = cv2.imread("mask.png", 0)
g = cv2.resize(cv2.imread(gen), (X1-X0, Y1-Y0), interpolation=cv2.INTER_LANCZOS4)
full = img.copy(); full[Y0:Y1, X0:X1] = g
# feather ~9px inward only, so alpha is exactly 0 outside the mask
inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
a = cv2.GaussianBlur(inner.astype(np.float32)/255, (0, 0), 4.5)
a[m == 0] = 0; a = a[..., None]
res = (full*a + img*(1-a)).round().astype(np.uint8)
res[m == 0] = img[m == 0]
assert np.array_equal(res[m == 0], img[m == 0])
cv2.imwrite(out, res, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(out.replace(".jpg", "_frontrow_zoom.jpg"), cv2.resize(res[380:720, 160:1120], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
print("pixels outside mask unchanged before JPEG encoding")
