# Analisis Citra Termal

Aplikasi Python pendamping artikel tentang radiasi benda hitam, suhu permukaan,
Surface Urban Heat Island (SUHI), dan indikasi hotspot kebakaran lahan.

## Instalasi

Gunakan Python 3.10 atau lebih baru. Dari folder repositori:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`rasterio` diperlukan untuk membaca/menulis GeoTIFF bergeoreferensi dan
memotong citra dengan `--bbox`. `tifffile` dapat membaca TIFF tanpa
georeferensi. `opencv-python` bersifat opsional dan hanya diperlukan untuk
mengakses kamera fisik. Untuk memasang dependensi pengujian, gunakan
`python -m pip install -r requirements-dev.txt`.

## Mulai cepat: demo tanpa citra satelit

```powershell
python thermal_analysis.py demo --out hasil_demo
```

Demo membuat adegan sintetis untuk memperagakan kalibrasi DN, estimasi SUHI,
dan deteksi hotspot kontekstual dua kanal. Hasilnya bukan pengamatan atau
validasi lapangan. `python thermal_analysis.py` tanpa argumen menjalankan demo
yang sama. Kurva radiasi Planck dan puncak Wien dapat dibuat terpisah:

```powershell
python thermal_analysis.py physics --out hasil_fisika
```

## Analisis Landsat 8/9 Level-1

1. Unduh adegan Landsat Collection 2 Level-1 dari USGS EarthExplorer dan
   ekstrak isinya. Untuk indeks NDVI/NDBI, emisivitas berbasis NDVI, dan mask
   kota heuristik, adegan perlu menyertakan Band 4, 5, dan 6.
2. Contoh pemrosesan area Surabaya:

```powershell
python thermal_analysis.py landsat `
  --scene-dir C:\data\LC09_xxx `
  --bbox 112.55,-7.40,112.90,-7.15 `
  --auto-urban --buffer-px 150 --gap-px 10 `
  --out hasil_surabaya
```

Gunakan `--urban-mask C:\data\mask_kota.tif` untuk batas kota yang ditentukan
sendiri. Mask otomatis NDBI > 0 dan NDVI < 0,2 hanyalah heuristik, bukan
pengganti batas administratif atau klasifikasi tutupan lahan tervalidasi.
Nilai `--buffer-px` dan `--gap-px` diukur dalam piksel, bukan kilometer.

Program mengonversi DN ke radiansi TOA dan suhu kecerahan memakai konstanta
dari metadata MTL. Bila Band 4 dan 5 tersedia, emisivitas diestimasi dari NDVI;
jika tidak, gunakan `--emissivity` untuk nilai tetap. Estimasi LST yang
dihasilkan hanya mengoreksi emisivitas dan **belum mengoreksi atmosfer**.
Jangan menyebut suhu kecerahan sebagai LST. Untuk analisis publikasi, gunakan
mask kualitas awan/bayangan, batas wilayah yang dapat dipertanggungjawabkan,
serta bandingkan dengan produk Landsat Collection 2 Surface Temperature atau
data independen.

Keluaran utama:

- `peta_landsat.png`: suhu kecerahan, estimasi LST, dan anomali termal lokal.
- `suhu_kecerahan_C.npy` dan `lst_C.npy`; GeoTIFF `.tif` juga ditulis bila
  rasterio tersedia dan masukan memiliki georeferensi.
- `ringkasan.json`: statistik suhu dan ΔT_SUHI bila mask kota digunakan.
- `hotspot_landsat.csv`: anomali lokal satu kanal. Ini bukan deteksi api aktif
  MODIS dan bukan konfirmasi kebakaran.

## Siapkan citra satelit Surabaya (tanpa akun EarthExplorer)

Untuk jalur yang lebih mudah, skrip pengunduh mencari adegan Landsat 8/9
Collection 2 Level-2 publik dengan tutupan awan katalog terendah pada rentang
Juni-Oktober 2026, lalu mengunduh potongan area Surabaya langsung dari
Microsoft Planetary Computer:

```powershell
py -3.13 .\scripts\download_landsat_scene.py `
  --out .\data\surabaya_landsat
```

Skrip menyimpan band ST_B10, SR_B4/B5/B6, QA_PIXEL, metadata MTL, dan
`scene.json`. Untuk rentang tanggal atau area lain, gunakan `--start-date`,
`--end-date`, dan `--bbox barat,selatan,timur,utara`. Perlu koneksi internet.

Proses hasil unduhan menjadi peta LST, anomali lokal, dan (opsional) SUHI:

```powershell
py -3.13 .\thermal_analysis.py landsat-l2 `
  --scene-dir .\data\surabaya_landsat `
  --auto-urban --buffer-px 150 --gap-px 10 `
  --out .\hasil_surabaya
```

Alur Level-2 memakai faktor skala dan offset pada MTL untuk mengubah ST_B10
menjadi Kelvin, lalu Celsius. Piksel fill, awan, cirrus, bayangan awan, dan
salju dikeluarkan menggunakan bit QA_PIXEL 0-5. Produk Level-2 sudah
memperhitungkan koreksi emisivitas dan atmosfer USGS; ini berbeda dari alur
Level-1 di atas yang menurunkan suhu kecerahan dan hanya mengoreksi emisivitas.
Hasil Level-2 cocok untuk peta suhu permukaan. Mask kota `--auto-urban`
tetap heuristik; untuk angka SUHI yang dapat dipertanggungjawabkan, sebaiknya
gunakan batas kota resmi dengan `--urban-mask`.

Keluaran Level-2 mencakup `peta_landsat_l2.png`, `lst_landsat_l2_C.tif`,
`anomali_landsat_l2.csv`, dan `ringkasan_landsat_l2.json`. Scene dan tanggal
perekaman dicatat di ringkasan agar sumber data dapat ditelusuri.

## Deteksi hotspot dua kanal

Sediakan dua raster suhu yang sudah disiapkan dan selaras secara spasial:

```powershell
python thermal_analysis.py hotspot `
  --t4 C:\data\t4_kelvin.tif `
  --t11 C:\data\t11_kelvin.tif `
  --out hasil_hotspot
```

Masukan default adalah Kelvin; tambahkan `--celsius` jika raster berisi
Celsius. Pengujian dua kanal bersifat kontekstual dan disederhanakan, bukan
implementasi resmi MODIS Collection 6. Tanpa `--t4`, program hanya menandai
anomali lokal dari kanal tunggal, yang lebih terbatas. Hotspot adalah indikasi
awal dan perlu diverifikasi dengan tingkat kepercayaan produk, kondisi awan,
serta data lapangan atau sumber independen.

## Pemantauan FIRMS (opsional)

FIRMS menampilkan deteksi satelit near-real-time, bukan video langsung.
Dapatkan MAP_KEY dari NASA FIRMS, lalu jalankan:

```powershell
$env:FIRMS_MAP_KEY = "KUNCI_ANDA"
python thermal_analysis.py firms --bbox 111,-8.8,114.5,-6.8 --interval 30
```

Untuk menguji tampilan tanpa jaringan atau kunci:

```powershell
python thermal_analysis.py firms --simulate --once --no-window --out hasil_firms
```

## Kamera termal (opsional)

Simulasi dapat dijalankan tanpa kamera:

```powershell
python thermal_analysis.py camera --source sim --frames 30 --no-window
```

Kamera fisik membutuhkan OpenCV. Hanya kamera radiometrik yang menghasilkan
data suhu terkalibrasi; frame 8-bit/webcam hanya memberikan skala suhu relatif.

## Struktur kode

```text
thermal_analysis.py              Entry point kompatibel
thermal_analysis_app/
  physics.py                     Hukum Planck, Wien, dan konstanta
  landsat_math.py                Kalibrasi, NDVI/NDBI, emisivitas, dan SUHI
  hotspots.py                    Deteksi kontekstual dan anomali lokal
  raster_io.py                   I/O raster dan CSV
  visualization.py               Peta dan figur
  processing.py                  Alur Landsat dan hotspot
  demo.py                        Adegan sintetis dan demonstrasi
  live.py                        FIRMS dan kamera
  physics_cli.py                 Visualisasi persamaan fisika
  cli.py                         Argumen command line
scripts/
  download_landsat_scene.py      Pencarian dan unduh crop Landsat Level-2
tests/
  test_science.py                Uji rumus dan analisis inti
```

Artikel yang menjadi dasar aplikasi menjelaskan kerangka analisis berbasis
literatur dan belum melaporkan pemrosesan adegan satelit tertentu. Karena itu,
hasil demo maupun hasil citra baru dari aplikasi ini tidak boleh dianggap
sebagai angka hasil penelitian artikel tanpa pemilihan data, kontrol kualitas,
dan validasi yang sesuai.

## Pengujian

```powershell
python -m pytest
```
