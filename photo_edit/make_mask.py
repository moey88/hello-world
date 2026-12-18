import sys, cv2, numpy as np
src = sys.argv[1]
img = cv2.imread(src); assert img is not None and img.shape[:2] == (720, 1600), img.shape if img is not None else None
m = np.zeros((720, 1600), np.uint8)
P = lambda pts: np.array(pts, np.int32)
lamb = [(330,612),(345,590),(390,575),(425,530),(445,490),(470,476),(500,488),(520,522),(560,522),(600,518),(640,522),(700,522),(730,526),(760,522),(785,532),(830,538),(872,543),(882,560),(872,580),(882,600),(860,612),(820,607),(800,632),(770,642),(720,622),(660,632),(600,642),(540,648),(480,652),(460,642),(420,630),(380,622),(345,632)]
tray = [(240,720),(246,700),(462,572),(520,572),(915,612),(918,720)]
for poly in (lamb, tray):
    cv2.fillPoly(m, [P(poly)], 255)  # separately, so overlaps are not cut out
cv2.line(m, (260,551), (994,563), 255, 16)
cv2.line(m, (348,608), (442,512), 255, 16)
for a, b in [((282,493),(313,692)), ((818,522),(842,608)), ((908,493),(962,720)), ((918,612),(1018,720))]:
    cv2.rectangle(m, a, b, 255, -1)
# extension cable running from the motor to the crouching man's boot (stops below the boot)
cable = [(1005,705),(1022,698),(1050,690),(1063,680),(1060,665),(1045,645),(1030,630),(1027,620),(1040,612),(1070,604),(1100,596),(1112,588),(1112,578),(1100,571),(1102,566),(1114,563)]
cv2.polylines(m, [P(cable)], False, 255, 8)
cv2.polylines(m, [P([(1008,702),(1030,705),(1055,712),(1072,720)])], False, 255, 8)
cv2.polylines(m, [P([(1020,700),(1018,720)])], False, 255, 8)
m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))  # ~7px radius
# fill small enclosed floor patches only (not large floor areas enclosed by the cable loop)
n, lab, st, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=4)
for i in range(1, n):
    x, y, w, h, area = st[i]
    if area < 1500 and x > 0 and y > 0 and x + w < 1600 and y + h < 720:
        m[lab == i] = 255
        print("filled patch", (x, y, w, h), area)
cv2.imwrite("mask.png", m)
ov = img.copy(); ov[m > 0] = (0.45*ov[m > 0] + 0.55*np.array([0, 0, 255])).astype(np.uint8)
cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
cv2.rectangle(ov, (160, 400), (1120, 719), (255, 200, 0), 2)  # crop sent to the model
cv2.imwrite("mask_overlay.jpg", ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("mask pixels:", int((m > 0).sum()))
