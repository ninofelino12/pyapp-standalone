import os
import io
import json
import base64
from PIL import Image
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))
    load_dotenv()
except Exception:
    pass
from flask import Flask, render_template, request, send_file, jsonify, abort
from werkzeug.utils import secure_filename

import firestore_access as fa
import yolo_detector as yd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_IMAGE_DIR = os.environ.get('SERVER_IMAGE_DIR', os.path.join(BASE_DIR, 'server_images'))
MODEL_PATH = os.environ.get('YOLO_MODEL_PATH', os.path.join(BASE_DIR, 'models', 'yolov8n.onnx'))
PORT = int(os.environ.get('PYAPP_PORT') or (os.environ.get('PORT') if os.environ.get('PORT') not in (None, '', '8080') else '5000'))

app = Flask(__name__, template_folder='templates', static_folder='static')

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif'}


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMAGE_EXT


def list_folders(root):
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            imgs = [f for f in os.listdir(p) if is_image(f)] if os.path.isdir(p) else []
            out.append({'name': name, 'path': p, 'count': len(imgs)})
    # root itself as an album too
    root_imgs = [f for f in os.listdir(root) if os.path.isfile(os.path.join(root, f)) and is_image(f)] if os.path.isdir(root) else []
    out.insert(0, {'name': '(root)', 'path': root, 'count': len(root_imgs)})
    return out


def list_images(folder):
    out = []
    if not os.path.isdir(folder):
        return out
    root = os.path.realpath(SERVER_IMAGE_DIR)
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and is_image(name):
            rel = os.path.relpath(p, root).replace(os.sep, '/')
            out.append({'name': name, 'path': p, 'rel': rel})
    return out


@app.route('/')
def index():
    fs_ok = fa.available()
    albums = []
    if fs_ok:
        for mode, label in fa.MODES:
            try:
                items = fa.list_items(mode, limit=5)
                albums.append({'type': 'firestore', 'key': mode, 'label': label, 'count': len(items), 'preview': items[:4]})
            except Exception as e:
                albums.append({'type': 'firestore', 'key': mode, 'label': label, 'count': 0, 'error': str(e)})
    folders = list_folders(SERVER_IMAGE_DIR)
    return render_template('index.html', fs_ok=fs_ok, albums=albums, folders=folders, server_image_dir=SERVER_IMAGE_DIR)


@app.route('/album/<mode>')
def album(mode):
    if mode not in [m[0] for m in fa.MODES]:
        abort(404)
    try:
        items = fa.list_items(mode)
    except Exception as e:
        items = []
        err = str(e)
    else:
        err = None
    label = dict(fa.MODES).get(mode, mode)
    return render_template('album.html', mode=mode, label=label, items=items, error=err)


@app.route('/image/<mode>/<doc_id>')
def image(mode, doc_id):
    if mode not in [m[0] for m in fa.MODES]:
        abort(404)
    b = fa.get_image_bytes(mode, doc_id)
    if not b:
        abort(404)
    return send_file(io.BytesIO(b), mimetype='image/jpeg')


@app.route('/folders')
def folders():
    return render_template('folders.html', folders=list_folders(SERVER_IMAGE_DIR), server_image_dir=SERVER_IMAGE_DIR)


@app.route('/file/<path:relpath>')
def serve_file(relpath):
    root = os.path.realpath(SERVER_IMAGE_DIR)
    target = os.path.realpath(os.path.join(root, relpath))
    if not (target == root or target.startswith(root + os.sep)):
        abort(403)
    if not os.path.isfile(target):
        abort(404)
    return send_file(target)


@app.route('/folder/')
@app.route('/folder/<path:foldername>')
def folder(foldername=''):
    # foldername may be nested; resolve safely
    safe = foldername.strip('/')
    root = os.path.realpath(SERVER_IMAGE_DIR)
    target = os.path.realpath(os.path.join(root, safe))
    if not (target == root or target.startswith(root + os.sep)):
        abort(403)
    if not os.path.isdir(target):
        abort(404)
    imgs = list_images(target)
    return render_template('folder.html', foldername=safe if safe else '(root)', folder_path=target, images=imgs)


@app.route('/detect', methods=['POST'])
def detect_one():
    data = request.get_json(silent=True) or {}
    rel = data.get('path') or data.get('file')
    if not rel:
        abort(400)
    root = os.path.realpath(SERVER_IMAGE_DIR)
    target = os.path.realpath(os.path.join(root, rel))
    if not (target == root or target.startswith(root + os.sep)):
        abort(403)
    if not os.path.isfile(target):
        abort(404)
    orig = Image.open(target).convert('RGB')
    annotated, dets = yd.detect(orig.copy(), MODEL_PATH)
    buf = io.BytesIO()
    annotated.save(buf, format='JPEG', quality=85)
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')

    crops = []
    for d in dets:
        box = (int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2']))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            continue
        crop = orig.crop(box)
        cbuf = io.BytesIO()
        crop.save(cbuf, format='JPEG', quality=85)
        cbuf.seek(0)
        crops.append(base64.b64encode(cbuf.getvalue()).decode('ascii'))

    return jsonify({'image': b64, 'crops': crops, 'detections': dets, 'count': len(dets)})


@app.route('/detect_fs', methods=['POST'])
def detect_fs():
    data = request.get_json(silent=True) or {}
    mode = data.get('mode')
    doc_id = data.get('id')
    if mode not in [m[0] for m in fa.MODES] or not doc_id:
        abort(400)
    b = fa.get_image_bytes(mode, doc_id)
    if not b:
        abort(404)
    try:
        img = Image.open(io.BytesIO(b)).convert('RGB')
    except Exception:
        abort(400)
    annotated, dets = yd.detect(img, MODEL_PATH)
    buf = io.BytesIO()
    annotated.save(buf, format='JPEG', quality=85)
    buf.seek(0)
    annotated_b64 = base64.b64encode(buf.getvalue()).decode('ascii')

    crops = []
    for d in dets:
        box = (int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2']))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            continue
        crop = img.crop(box)
        cbuf = io.BytesIO()
        crop.save(cbuf, format='JPEG', quality=85)
        cbuf.seek(0)
        crops.append(base64.b64encode(cbuf.getvalue()).decode('ascii'))

    return jsonify({'image': annotated_b64, 'crops': crops, 'detections': dets, 'count': len(dets)})


@app.route('/detect_page/')
@app.route('/detect_page/<path:foldername>')
def detect_page(foldername=''):
    safe = foldername.strip('/')
    root = os.path.realpath(SERVER_IMAGE_DIR)
    target = os.path.realpath(os.path.join(root, safe)) if safe else root
    if not (target == root or target.startswith(root + os.sep)):
        abort(403)
    imgs = list_images(target)
    return render_template('detect.html', foldername=safe if safe else '(root)', images=imgs)


@app.route('/health')
def health():
    return jsonify({'ok': True, 'firestore': fa.available(), 'model': os.path.exists(MODEL_PATH)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=False)
