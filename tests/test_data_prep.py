"""Unit tests for RDD2022 data validation, Pascal VOC XML parsing, deduplication, and splitting."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadcare.data_prep import (
    infer_country_from_filename,
    parse_voc_xml,
    parse_yolo_label,
    prepare_dataset,
    validate_image,
)


def _create_dummy_jpg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.imwrite(str(path), img)


def test_parse_voc_xml_maps_4_classes_and_skips_excluded(tmp_path: Path) -> None:
    xml_file = tmp_path / "Japan_0001.xml"
    xml_file.write_text(
        """<annotation>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object><name>D00</name><bndbox><xmin>60</xmin><ymin>120</ymin><xmax>180</xmax><ymax>360</ymax></bndbox></object>
  <object><name>D40</name><bndbox><xmin>300</xmin><ymin>300</ymin><xmax>420</xmax><ymax>420</ymax></bndbox></object>
  <object><name>D44</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>
  <object><name>D10</name><bndbox><xmin>100</xmin><ymin>100</ymin><xmax>100</xmax><ymax>150</ymax></bndbox></object>
</annotation>""",
        encoding="utf-8",
    )
    boxes, skipped = parse_voc_xml(xml_file, 600, 600)
    assert len(boxes) == 2
    assert boxes[0][0] == 0
    assert boxes[1][0] == 3
    assert skipped["excluded_code_D44"] == 1
    assert skipped["degenerate_box"] == 1


def test_parse_yolo_label_validation(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "9 0.5 0.5 0.2 0.2\n"
        "1 1.5 0.5 0.2 0.2\n"
        "bad line\n",
        encoding="utf-8",
    )
    boxes, skipped = parse_yolo_label(lbl)
    assert len(boxes) == 1
    assert skipped["out_of_range_class_9"] == 1
    assert skipped["out_of_bounds_yolo_box"] == 1
    assert skipped["malformed_yolo_line"] == 1


def test_prepare_dataset_deduplicates_and_prevents_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"

    for i in range(10):
        img_p = raw_dir / "images" / f"Japan_{i:04d}.jpg"
        lbl_p = raw_dir / "labels" / f"Japan_{i:04d}.txt"
        _create_dummy_jpg(img_p, (i * 20, 50, 100))
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text(f"{i % 4} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    dup_img = raw_dir / "images" / "Japan_duplicate.jpg"
    dup_lbl = raw_dir / "labels" / "Japan_duplicate.txt"
    _create_dummy_jpg(dup_img, (0, 50, 100))
    dup_lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    corrupt_img = raw_dir / "images" / "India_corrupt.jpg"
    corrupt_img.write_bytes(b"not-a-jpg")

    report = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, seed=42)
    assert report["leakage_check_passed"] is True
    assert report["total_valid_unique_images"] == 10
    assert report["skipped_or_filtered"]["duplicate_image_hash"] == 1
    assert report["skipped_or_filtered"]["unreadable_image"] == 1
    assert (out_dir / "data.yaml").exists()


def test_infer_country_and_validate_image(tmp_path: Path) -> None:
    assert infer_country_from_filename("Norway_001234.jpg") == "Norway"
    assert infer_country_from_filename("United_States_0001.jpg") == "United States"
    assert infer_country_from_filename("custom.jpg") == "Unknown"

    missing = tmp_path / "missing.jpg"
    ok, _, _, reason = validate_image(missing)
    assert not ok
    assert reason == "empty_or_missing"
