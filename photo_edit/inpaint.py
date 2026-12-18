# usage: python3 inpaint.py BASE.png SEED OUT.png X0 X1 MASKFILE
# Inpaints crop x X0..X1, y 400..720 of BASE with FLUX.1 Fill (HF Space); writes OUT = BASE with that crop's mask filled.
import sys, shutil, cv2, numpy as np
from gradio_client import Client, handle_file
base, seed, out, X0, X1, mfile = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
Y0, Y1 = 400, 720
PROMPT = ("concrete warehouse floor, seated people's lower legs and feet resting naturally on the floor, "
          "matching their clothing, daylight, photo-realistic")
full = cv2.imread(base); m = cv2.imread(mfile, 0)
crop = full[Y0:Y1, X0:X1]; mc = m[Y0:Y1, X0:X1]
h, w = crop.shape[:2]; s = 1024 / w; W, H = 1024, int(round(h * s / 8)) * 8
cv2.imwrite("crop.png", cv2.resize(crop, (W, H), interpolation=cv2.INTER_LANCZOS4))
layer = np.zeros((H, W, 4), np.uint8); layer[cv2.resize(mc, (W, H), interpolation=cv2.INTER_NEAREST) > 0] = 255
cv2.imwrite("layer.png", layer)
c = Client("black-forest-labs/FLUX.1-Fill-dev", verbose=False)
res, used = c.predict({"background": handle_file("crop.png"), "layers": [handle_file("layer.png")],
                       "composite": handle_file("crop.png"), "id": None},
                      PROMPT, seed, False, W, H, 30, 28, api_name="/infer")
g = cv2.resize(cv2.imread(res), (w, h), interpolation=cv2.INTER_AREA)
patch = full[Y0:Y1, X0:X1]; patch[mc > 0] = g[mc > 0]   # hard fill inside mask; final feathered blend is done by composite.py
cv2.imwrite(out, full); shutil.copy(res, out.replace(".png", "_raw.png")); print("seed", used, "->", out)
