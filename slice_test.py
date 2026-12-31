import time
import cv2
import numpy as np
import onnxruntime as ort

img = cv2.imread("downloads/Sun_Ray_Shopping_Center.jpg")
H, W = img.shape[:2]
sess = ort.InferenceSession("downloads/yolox_s.onnx", providers=["CPUExecutionProvider"])
VEHICLES = [2, 5, 7]  # COCO: car, bus, truck
CONF, IOU, SIZE = 0.35, 0.5, 640


def detect(crop, ox=0, oy=0):
    r = min(SIZE / crop.shape[0], SIZE / crop.shape[1])
    small = cv2.resize(crop, (round(crop.shape[1] * r), round(crop.shape[0] * r)))
    pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
    pad[:small.shape[0], :small.shape[1]] = small
    out = sess.run(None, {sess.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    grids, strides = [], []
    for s in (8, 16, 32):
        n = SIZE // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, s = np.concatenate(grids), np.concatenate(strides)
    xy, wh = (out[:, :2] + g) * s / r, np.exp(out[:, 2:4]) * s / r
    score = out[:, 4] * out[:, 5:][:, VEHICLES].max(1)
    keep = score > CONF
    boxes = np.hstack((xy - wh / 2, xy + wh / 2))[keep] + [ox, oy, ox, oy]
    return boxes, score[keep]


def nms(boxes, scores):
    if not len(boxes):
        return boxes
    wh = np.hstack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
    idx = cv2.dnn.NMSBoxes(wh.tolist(), scores.tolist(), CONF, IOU)
    return boxes[np.array(idx).reshape(-1)]


def starts(total, size, step):
    return sorted({min(p, total - size) for p in range(0, total, step)})


t = time.time()
full = nms(*detect(img))
t_full = time.time() - t

t = time.time()
parts = [detect(img)]
tiles = 0
for y in starts(H, SIZE, 480):
    for x in starts(W, SIZE, 480):
        b, s = detect(img[y:y + SIZE, x:x + SIZE], x, y)
        # drop boxes cut by an inner tile edge; the overlapping neighbour sees them whole
        ok = ~(((b[:, 0] < x + 4) & (x > 0)) | ((b[:, 1] < y + 4) & (y > 0)) |
               ((b[:, 2] > x + SIZE - 4) & (x + SIZE < W)) | ((b[:, 3] > y + SIZE - 4) & (y + SIZE < H)))
        parts.append((b[ok], s[ok]))
        tiles += 1
sliced = nms(np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
t_sliced = time.time() - t

print(f"whole image : {len(full)} vehicles, {t_full:.2f} s, 1 model run")
print(f"sliced      : {len(sliced)} vehicles, {t_sliced:.2f} s, {tiles + 1} model runs")

for boxes, name, colour in ((full, "result_full.jpg", (60, 90, 255)), (sliced, "result_sliced.jpg", (110, 230, 60))):
    out = img.copy()
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 5)
    cv2.imwrite(name, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
