# thermal_analysis.py: panduan singkat

Pasang dependensi (sekali saja):

```
pip install numpy scipy matplotlib rasterio tifffile opencv-python
```

(`opencv-python` hanya untuk kamera termal asli; `rasterio` untuk GeoTIFF dan `--bbox`.)

## A. Hasil dari citra satelit ASLI (untuk bagian Hasil jurnal)

1. Daftar akun gratis di USGS EarthExplorer (earthexplorer.usgs.gov).
2. Cari **Landsat 8/9 Collection 2 Level-1**, area Surabaya, musim kemarau
   (Jun-Okt), tutupan awan < 10%.
3. Unduh produk (Level-1 GeoTIFF). Ekstrak ke satu folder. Folder harus berisi
   `*_MTL.txt`, `*_B4.TIF`, `*_B5.TIF`, `*_B6.TIF`, `*_B10.TIF`.
4. Jalankan (contoh bounding box Surabaya, ubah sesuai kajian):

```
python thermal_analysis.py landsat --scene-dir C:\data\LC09_xxx ^
    --bbox 112.55,-7.40,112.90,-7.15 --auto-urban --buffer-px 150 --gap-px 10 ^
    --out hasil_surabaya
```

Keluaran: `peta_landsat.png`, `lst_C.tif`, `suhu_kecerahan_C.tif`,
`ringkasan.json` (berisi ΔT_SUHI), `hotspot_landsat.csv`.

Catatan metodologi untuk naskah:
- `--auto-urban` hanya heuristik (NDBI > 0 dan NDVI < 0,2). Untuk publikasi,
  lebih baik pakai batas wilayah resmi lewat `--urban-mask`.
- Piksel air (NDVI < 0) dikeluarkan dari zona rujukan agar laut tidak
  menggelembungkan SUHI.
- LST di sini hanya dikoreksi emisivitas (belum atmosfer). Bandingkan dengan
  produk Landsat Collection 2 Surface Temperature.
- Cantumkan ID adegan, tanggal, dan jam perekaman di naskah.

## B. Live

**Hotspot near-real-time (FIRMS)**, dengan MAP_KEY gratis dari
firms.modaps.eosdis.nasa.gov/api/map_key/ :

```
python thermal_analysis.py firms --map-key KUNCI --bbox 111,-8.8,114.5,-6.8 --interval 30
```

Peta diperbarui tiap 30 menit. Data satelit baru tersedia beberapa jam setelah
lintasan, jadi ini near-real-time, bukan video langsung. Uji tanpa kunci:
tambahkan `--simulate`.

**Kamera termal**:

```
python thermal_analysis.py camera --source sim                  # simulasi
python thermal_analysis.py camera --source 0 --y16 --raw-scale 0.01
```

- Kamera radiometrik 16-bit (mis. Lepton/PureThermal): suhu akurat.
- Kamera 8-bit atau webcam: suhu hanya relatif (diberi peringatan oleh program).
- `--emissivity 0.95 --t-refl 25` menerapkan koreksi emisivitas pita lebar.
