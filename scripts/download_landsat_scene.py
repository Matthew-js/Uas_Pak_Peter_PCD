#!/usr/bin/env python3
"""Download a cropped Landsat Collection 2 Level-2 scene from public STAC."""

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
ASSET_KEYS = ("lwir11", "red", "nir08", "swir16", "qa_pixel")


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def search_scene(bbox, start_date, end_date):
    params = urllib.parse.urlencode(
        {
            "collections": "landsat-c2-l2",
            "bbox": ",".join(str(value) for value in bbox),
            "datetime": (
                f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"
            ),
            "limit": "100",
        }
    )
    result = fetch_json(f"{STAC_SEARCH}?{params}")
    scenes = [
        item
        for item in result.get("features", [])
        if item.get("properties", {}).get("platform") in ("landsat-8", "landsat-9")
        and item.get("properties", {}).get("eo:cloud_cover") is not None
    ]
    if not scenes:
        raise SystemExit(
            "Tidak ada adegan Landsat 8/9 pada lokasi dan rentang tanggal ini."
        )
    return min(
        scenes,
        key=lambda item: float(item["properties"]["eo:cloud_cover"]),
    )


def signed_asset_url(href):
    query = urllib.parse.urlencode({"href": href})
    result = fetch_json(f"{STAC_SIGN}?{query}")
    if "href" not in result:
        raise RuntimeError("Layanan penandatanganan aset tidak mengembalikan URL.")
    return result["href"]


def crop_asset(href, bbox, destination):
    signed_url = signed_asset_url(href)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF",
    ):
        with rasterio.open(signed_url) as source:
            projected_bbox = transform_bounds(
                "EPSG:4326", source.crs, *bbox, densify_pts=21
            )
            window = from_bounds(*projected_bbox, transform=source.transform)
            window = window.round_offsets().round_lengths()
            window = window.intersection(
                Window(0, 0, source.width, source.height)
            )
            if window.width <= 0 or window.height <= 0:
                raise SystemExit(
                    f"Area kajian tidak beririsan dengan citra: {destination.name}"
                )
            data = source.read(1, window=window)
            profile = source.profile.copy()
            profile.update(
                driver="GTiff",
                height=data.shape[0],
                width=data.shape[1],
                count=1,
                transform=source.window_transform(window),
                compress="deflate",
            )
    with rasterio.open(destination, "w", **profile) as output:
        output.write(data, 1)


def download_metadata(href, destination):
    signed_url = signed_asset_url(href)
    with urllib.request.urlopen(signed_url, timeout=60) as response:
        destination.write_bytes(response.read())


def parse_bbox(value):
    try:
        bbox = tuple(float(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "bbox harus berisi empat angka dipisahkan koma."
        ) from error
    if len(bbox) != 4:
        raise argparse.ArgumentTypeError(
            "bbox harus berformat barat,selatan,timur,utara."
        )
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise argparse.ArgumentTypeError("batas koordinat bbox tidak valid.")
    return bbox


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Cari adegan Landsat Level-2 berawan rendah dan unduh "
            "potongan citra area kajian."
        )
    )
    parser.add_argument(
        "--bbox",
        type=parse_bbox,
        default=parse_bbox("112.50,-7.45,112.95,-7.10"),
        help="barat,selatan,timur,utara dalam derajat (default: Surabaya)",
    )
    parser.add_argument("--start-date", default="2026-06-01")
    parser.add_argument("--end-date", default="2026-10-31")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data") / "surabaya_landsat",
        help="folder keluaran untuk raster dan metadata",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    scene = search_scene(args.bbox, args.start_date, args.end_date)
    args.out.mkdir(parents=True, exist_ok=True)

    assets = scene.get("assets", {})
    missing = [key for key in ASSET_KEYS + ("mtl.txt",) if key not in assets]
    if missing:
        raise SystemExit("Aset scene tidak lengkap: " + ", ".join(missing))

    for key in ASSET_KEYS:
        href = assets[key]["href"]
        filename = Path(urllib.parse.urlparse(href).path).name
        destination = args.out / filename
        print(f"Mengunduh potongan {key}: {filename}")
        crop_asset(href, args.bbox, destination)

    mtl_href = assets["mtl.txt"]["href"]
    mtl_path = args.out / Path(urllib.parse.urlparse(mtl_href).path).name
    print(f"Mengunduh metadata: {mtl_path.name}")
    download_metadata(mtl_href, mtl_path)

    properties = scene["properties"]
    metadata = {
        "source": "USGS Landsat Collection 2 Level-2 via Microsoft Planetary Computer",
        "collection_id": "landsat-c2-l2",
        "scene_id": scene["id"],
        "platform": properties["platform"],
        "acquired": properties["datetime"],
        "scene_cloud_cover_percent": properties["eo:cloud_cover"],
        "cloud_cover_land_percent": properties.get("landsat:cloud_cover_land"),
        "bbox_wgs84": list(args.bbox),
        "stac_item": (
            "https://planetarycomputer.microsoft.com/api/stac/v1/"
            "collections/landsat-c2-l2/items/"
            + urllib.parse.quote(scene["id"], safe="")
        ),
        "data_policy": "USGS Landsat data are public domain",
    }
    (args.out / "scene.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Adegan terpilih: {scene['id']}")
    print(
        "Tutupan awan katalog: "
        f"{float(properties['eo:cloud_cover']):.2f}%"
    )
    print(f"Folder data siap diproses: {args.out}")


if __name__ == "__main__":
    main()
