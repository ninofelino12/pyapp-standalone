"""Halaman utama (Streamlit) untuk Album Firestore + YOLO."""
import os
import io

import streamlit as st
from PIL import Image

import firestore_access as fa
import yolo_detector as yd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_IMAGE_DIR = os.environ.get('SERVER_IMAGE_DIR', os.path.join(BASE_DIR, 'server_images'))
MODEL_PATH = os.environ.get('YOLO_MODEL_PATH', os.path.join(BASE_DIR, 'models', 'yolov8n.onnx'))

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
            imgs = [f for f in os.listdir(p) if is_image(f)]
            out.append({'name': name, 'count': len(imgs)})
    root_imgs = [f for f in os.listdir(root) if os.path.isfile(os.path.join(root, f)) and is_image(f)] if os.path.isdir(root) else []
    out.insert(0, {'name': '(root)', 'count': len(root_imgs)})
    return out


def list_images(folder):
    out = []
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and is_image(name):
            out.append({'name': name, 'path': p})
    return out


# Muat secret Streamlit Cloud ke environment (agar firestore_access membacanya)
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(str(_k), str(_v))
except Exception:
    pass

SERVER_IMAGE_DIR = os.environ.get('SERVER_IMAGE_DIR', SERVER_IMAGE_DIR)
MODEL_PATH = os.environ.get('YOLO_MODEL_PATH', MODEL_PATH)

st.set_page_config(page_title='Album & YOLO', layout='wide')
st.title('Album & YOLO')

fs_ok = fa.available()
st.markdown(f"**Firestore:** {'terhubung' if fs_ok else 'tidak terhubung'}")
st.caption(SERVER_IMAGE_DIR)

if fs_ok:
    st.subheader('Album Firestore')
    cols = st.columns(len(fa.MODES))
    for col, (mode, label) in zip(cols, fa.MODES):
        with col:
            st.markdown(f'**{label}**')
            try:
                items = fa.list_items(mode, limit=5)
            except Exception as e:
                st.error(str(e))
                items = []
            st.caption(f'{len(items)} item')
            for it in items[:4]:
                b = fa.get_image_bytes(mode, it['id'])
                if b:
                    st.image(b, use_container_width=True)
            if items:
                st.write(f"Mode: `{mode}`")

st.subheader('Folder Server (YOLO)')
folders = list_folders(SERVER_IMAGE_DIR)
if not folders:
    st.info(f'Belum ada folder gambar di {SERVER_IMAGE_DIR}')
else:
    for f in folders:
        with st.expander(f"{f['name']} ({f['count']} gambar)"):
            imgs = list_images(os.path.join(SERVER_IMAGE_DIR, '' if f['name'] == '(root)' else f['name']))
            if not imgs:
                st.write('Tidak ada gambar.')
                continue
            for img in imgs:
                st.image(img['path'], caption=img['name'], use_container_width=True)
                if st.button('Deteksi YOLO', key=img['path']):
                    orig = Image.open(img['path']).convert('RGB')
                    annotated, dets = yd.detect(orig.copy(), MODEL_PATH)
                    st.image(annotated, caption=f"{len(dets)} deteksi", use_container_width=True)
