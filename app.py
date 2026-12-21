import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

BATAS_YAKIN = 0.70
MODEL = 'model_cabai_4kelas.joblib'
TABEL = 'perbandingan_model_4kelas.csv'
TAMPILAN = {
    'matang': 'MATANG, siap petik',
    'belum_matang': 'BELUM MATANG',
    'busuk': 'BUSUK, tidak layak petik',
    'bukan_cabai': 'BUKAN CABAI',
}

st.set_page_config(page_title='Deteksi Kematangan Cabai', layout='centered')
st.title('Deteksi Kematangan Cabai')
st.write('Unggah foto cabai. Aplikasi akan memperkirakan apakah cabai matang, belum matang, busuk, atau bukan cabai.')

FILE_WAJIB = [MODEL, 'mobilenetv2.onnx', 'fitur.py', TABEL]
hilang = [f for f in FILE_WAJIB if not (BASE / f).exists()]
if hilang:
    st.error('Berkas berikut tidak ditemukan di folder aplikasi: ' + ', '.join(hilang))
    st.stop()

import fitur  # noqa: E402


@st.cache_resource
def muat_model():
    paket = joblib.load(BASE / MODEL)
    ekstraktor = fitur.Ekstraktor(BASE / 'mobilenetv2.onnx')
    return paket, ekstraktor


paket, ekstraktor = muat_model()

if paket.get('versi_sklearn') and paket['versi_sklearn'] != sklearn.__version__:
    st.warning(
        f"Versi scikit-learn di sini ({sklearn.__version__}) berbeda dengan saat model dilatih "
        f"({paket['versi_sklearn']}). Pasang versi yang sama di requirements.txt."
    )

with st.expander('Perbandingan model', expanded=False):
    tabel = pd.read_csv(BASE / TABEL)
    st.dataframe(tabel)

berkas = st.file_uploader('Pilih foto cabai (jpg, jpeg, png)', type=['jpg', 'jpeg', 'png'])
if berkas is None:
    st.info('Belum ada foto. Unggah foto untuk mulai.')
    st.stop()

img = ImageOps.exif_transpose(Image.open(berkas)).convert('RGB')
st.image(img, caption='Foto yang diunggah')

with st.spinner('Menganalisis foto...'):
    X = ekstraktor.ekstrak([np.array(img)])
    proba = paket['pipeline'].predict_proba(X)[0]

kelas = list(paket['pipeline'].classes_)
i = int(np.argmax(proba))
label = kelas[i]
yakin = float(proba[i])

if yakin >= BATAS_YAKIN:
    st.success(f"Hasil: {TAMPILAN.get(label, label)} (keyakinan {yakin:.0%})")
else:
    st.warning(
        f"Tidak yakin (keyakinan {yakin:.0%}). Coba foto ulang dengan cahaya yang lebih baik "
        "dan cabai terlihat jelas."
    )

st.subheader('Keyakinan per kelas')
for c, p in sorted(zip(kelas, proba), key=lambda x: -x[1]):
    st.text(f"{TAMPILAN.get(c, c)}: {p:.0%}")
    st.progress(float(p))
