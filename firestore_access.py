"""Akses gambar dari Firestore."""
import os
import firebase_admin
from firebase_admin import credentials, firestore

MODES = [
    ('foto', 'Foto'),
    ('ocr', 'Teks'),
    ('face', 'Wajah'),
    ('qr', 'QR'),
    ('barcode', 'Barcode'),
]

_client = None


def init():
    global _client
    if _client is not None:
        return _client
    project = os.environ.get('GOOGLE_CLOUD_PROJECT')
    creds_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    creds_json = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS_JSON')
    db_id = os.environ.get('FIRESTORE_DATABASE_ID', '(default)')
    if db_id == '':
        db_id = '(default)'

    if not firebase_admin._apps:
        if creds_json:
            import json
            cred = credentials.Certificate(json.loads(creds_json))
        elif creds_path and os.path.exists(creds_path):
            cred = credentials.Certificate(creds_path)
        else:
            cred = credentials.ApplicationDefault()
        opts = {}
        if project:
            opts['projectId'] = project
        firebase_admin.initialize_app(cred, opts)

    if db_id == '(default)':
        _client = firestore.client()
    else:
        _client = firestore.client(database_id=db_id)
    return _client


def available():
    try:
        init()
        return True
    except Exception as e:
        print('firestore init failed:', e)
        return False


def collection_name(mode):
    return 'camera_' + mode


def list_items(mode, limit=100):
    db = init()
    col = db.collection(collection_name(mode))
    q = col.order_by('waktu', direction=firestore.Query.DESCENDING).limit(limit)
    items = []
    for doc in q.stream():
        data = doc.to_dict() or {}
        meta = {
            'id': doc.id,
            'mode': mode,
            'waktu': None,
            'userid': data.get('userid', ''),
            'googleEmail': data.get('googleEmail', ''),
            'catatan': data.get('catatan', ''),
            'teks': data.get('teks', ''),
            'camera_id': data.get('camera_id', ''),
            'gps': None,
        }
        w = data.get('waktu')
        if w is not None:
            try:
                meta['waktu'] = w.isoformat() if hasattr(w, 'isoformat') else str(w)
            except Exception:
                meta['waktu'] = str(w)
        gps = data.get('gps')
        if gps is not None:
            try:
                meta['gps'] = {'lat': gps.latitude, 'lng': gps.longitude}
            except Exception:
                try:
                    meta['gps'] = {'lat': gps.get('latitude'), 'lng': gps.get('longitude')}
                except Exception:
                    meta['gps'] = None
        items.append(meta)
    return items


def get_image_bytes(mode, doc_id):
    db = init()
    doc = db.collection(collection_name(mode)).document(doc_id).get()
    if not doc.exists:
        return None
    data = doc.to_dict() or {}
    return data.get('gambar')


def delete_item(mode, doc_id):
    db = init()
    db.collection(collection_name(mode)).document(doc_id).delete()
