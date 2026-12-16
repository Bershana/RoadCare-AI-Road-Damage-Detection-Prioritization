"""Unit tests for RDD2022 data validation, Pascal VOC XML parsing, dHash deduplication, and splitting."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadcare.data_prep import (
    build_oversampled_train_list,
    compute_dhash,
    hamming_distance_hex,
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


def _create_textured_jpg(path: Path, seed: int, quality: int = 95, brightness_shift: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi * (2 + (seed % 5)), 128, dtype=np.float32)
    y = np.linspace(0, np.pi * (2 + ((seed * 3) % 5)), 128, dtype=np.float32)
    gx, gy = np.meshgrid(x, y)
    phase = (seed % 11) * 0.7
    base = 128.0 + 60.0 * np.sin(gx + phase) * np.cos(gy - phase) + rng.normal(0, 6, (128, 128))
    img = np.stack([base, base * 0.92, base * 0.85], axis=-1)
    if brightness_shift != 0:
        img = img + brightness_shift
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def test_parse_voc_xml_maps_4_classes_and_skips_excluded(tmp_path: Path) -> None:
    xml_file = tmp_path / "Japan_0001.xml"
    xml_file.write_text(
        """<annotation>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object><name>D00</name><bndbox><xmin>60</xmin><ymin>120</ymin><xmax>180</xmax><ymax>360</ymax></bndbox></object>
  <object><name>D40</name><bndbox><xmin>300</xmin><ymin>300</ymin><xmax>420</xmax><ymax>420</ymax></bndbox></object>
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
    assert skipped["duplicate_intra_image_box"] == 1
    assert skipped["excluded_code_D44"] == 1
    assert skipped["degenerate_box"] == 1


def test_parse_voc_xml_handles_malformed_file(tmp_path: Path) -> None:
    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<annotation><broken>", encoding="utf-8")
    boxes, skipped = parse_voc_xml(bad_xml, 600, 600)
    assert boxes == []
    assert skipped["malformed_xml_file"] == 1


def test_parse_yolo_label_validation(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "0 0.5 0.5 0.2 0.2\n"
        "9 0.5 0.5 0.2 0.2\n"
        "1 1.5 0.5 0.2 0.2\n"
        "2 0.5 0.5 0.001 0.001\n"
        "3 0.5 NaN 0.1 0.1\n"
        "bad line\n",
        encoding="utf-8",
    )
    boxes, skipped = parse_yolo_label(lbl)
    assert len(boxes) == 1
    assert skipped["duplicate_intra_image_box"] == 1
    assert skipped["out_of_range_class_9"] == 1
    assert skipped["out_of_bounds_yolo_box"] == 1
    assert skipped["tiny_degenerate_box"] == 1
    assert skipped["non_numeric_yolo_line"] == 1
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
    assert (out_dir / "dataset_distributions.png").exists()
    assert (out_dir / "train_balanced.txt").exists()


def test_perceptual_dhash_catches_reencoded_near_duplicates(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"

    for i in range(7):
        img_p = raw_dir / "images" / f"Czech_{i:04d}.jpg"
        lbl_p = raw_dir / "labels" / f"Czech_{i:04d}.txt"
        _create_textured_jpg(img_p, seed=100 + i, quality=95)
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text(f"{i % 4} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Re-encoded near-duplicate of Czech_0000 with lower JPEG quality and slight brightness shift
    near_dup = raw_dir / "images" / "Czech_near_dup.jpg"
    near_lbl = raw_dir / "labels" / "Czech_near_dup.txt"
    _create_textured_jpg(near_dup, seed=100, quality=65, brightness_shift=4)
    near_lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    h1 = compute_dhash(cv2.imread(str(raw_dir / "images" / "Czech_0000.jpg")))
    h2 = compute_dhash(cv2.imread(str(near_dup)))
    assert h1 is not None and h2 is not None
    assert hamming_distance_hex(h1, h2) <= 3

    report = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, seed=42, dedup_hamming_threshold=3)
    assert report["total_valid_unique_images"] == 7
    assert report["skipped_or_filtered"]["near_duplicate_dhash"] == 1


def test_oversampled_train_list_strictly_targets_train_rare_classes(tmp_path: Path) -> None:
    out_dir = tmp_path / "processed"
    for split, cls_id in [("train", 0), ("train", 3), ("val", 3), ("test", 3)]:
        img_p = out_dir / "images" / split / f"Norway_{split}_{cls_id}.jpg"
        lbl_p = out_dir / "labels" / split / f"Norway_{split}_{cls_id}.txt"
        _create_textured_jpg(img_p, seed=cls_id + len(split))
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text(f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    info = build_oversampled_train_list(out_dir, max_repeat=3)
    assert info["unique_train_images"] == 2
    assert info["oversampled_images"] == 1
    assert info["manifest_entries"] == 4
    manifest_lines = (out_dir / "train_balanced.txt").read_text(encoding="utf-8").splitlines()
    assert all("/images/train/" in ln for ln in manifest_lines)


def test_infer_country_and_validate_image(tmp_path: Path) -> None:
    assert infer_country_from_filename("Norway_001234.jpg") == "Norway"
    assert infer_country_from_filename("United_States_0001.jpg") == "United States"
    assert infer_country_from_filename("Czech_0001.jpg") == "Czech Republic"
    assert infer_country_from_filename("custom.jpg") == "Unknown"

    missing = tmp_path / "missing.jpg"
    ok, _, _, reason = validate_image(missing)
    assert not ok
    assert reason == "empty_or_missing"
