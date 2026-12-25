"""Deteksi objek YOLOv8 dengan ONNX Runtime."""
import os
import math
import numpy as np
from PIL import Image, ImageDraw

COCO_CLASSES = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush']

INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

_session = None
_model_path = None


def load_model(model_path):
    global _session, _model_path
    if _session is not None and _model_path == model_path:
        return _session
    import onnxruntime as ort
    _session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    _model_path = model_path
    return _session


def _preprocess(img):
    # letterbox
    w, h = img.size
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new('RGB', (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    dx = (INPUT_SIZE - nw) // 2
    dy = (INPUT_SIZE - nh) // 2
    canvas.paste(resized, (dx, dy))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0  # HWC
    # HWC -> CHW
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, 0).astype(np.float32)
    return arr, scale, dx, dy


def _nms(boxes):
    boxes = sorted(boxes, key=lambda b: b['score'], reverse=True)
    kept = []
    for b in boxes:
        ok = True
        for k in kept:
            # iou
            x1 = max(b['x1'], k['x1']); y1 = max(b['y1'], k['y1'])
            x2 = min(b['x2'], k['x2']); y2 = min(b['y2'], k['y2'])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            areaA = (b['x2'] - b['x1']) * (b['y2'] - b['y1'])
            areaB = (k['x2'] - k['x1']) * (k['y2'] - k['y1'])
            iou = inter / (areaA + areaB - inter + 1e-6)
            if iou >= IOU_THRESHOLD:
                ok = False
                break
        if ok:
            kept.append(b)
    return kept


def detect(image_path_or_pil, model_path):
    """Return (annotated PIL.Image, list of detections)."""
    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil).convert('RGB')
    else:
        img = image_path_or_pil.convert('RGB')

    session = load_model(model_path)
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    arr, scale, dx, dy = _preprocess(img)
    res = session.run([out_name], {inp_name: arr})[0]  # [1,84,N]
    data = res[0]  # [84,N]
    n = data.shape[1]

    boxes = []
    for i in range(n):
        cx = float(data[0, i])
        cy = float(data[1, i])
        w = float(data[2, i])
        h = float(data[3, i])
        best_cls = -1
        best_score = 0.0
        for c in range(80):
            s = float(data[4 + c, i])
            if s > best_score:
                best_score = s
                best_cls = c
        if best_score < CONF_THRESHOLD:
            continue
        x1 = (cx - w / 2 - dx) / scale
        y1 = (cy - h / 2 - dy) / scale
        x2 = (cx + w / 2 - dx) / scale
        y2 = (cy + h / 2 - dy) / scale
        # clamp
        x1 = max(0, min(img.width, x1))
        y1 = max(0, min(img.height, y1))
        x2 = max(0, min(img.width, x2))
        y2 = max(0, min(img.height, y2))
        boxes.append({
            'class': COCO_CLASSES[best_cls] if 0 <= best_cls < len(COCO_CLASSES) else ('cls' + str(best_cls)),
            'score': best_score,
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
        })

    kept = _nms(boxes)

    # draw
    draw = ImageDraw.Draw(img)
    for d in kept:
        color = (91, 140, 255)
        draw.rectangle([d['x1'], d['y1'], d['x2'], d['y2']], outline=color, width=3)
        label = "%s %.2f" % (d['class'], d['score'])
        # text background
        try:
            tw = draw.textlength(label)
        except Exception:
            tw = len(label) * 7
        th = 12
        draw.rectangle([d['x1'], d['y1'] - th - 4, d['x1'] + tw + 6, d['y1']], fill=color)
        draw.text((d['x1'] + 3, d['y1'] - th - 2), label, fill=(255, 255, 255))

    return img, kept
