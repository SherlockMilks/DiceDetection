"""Validate data and produce JSON/Markdown reports without changing inputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from dataset_tools import ROOT, image_files, group_id, read_labels


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(raw, split, image_size=832):
    raw_dirs = []
    for p in raw:
        raw_dirs.append(Path(p))
    split = Path(split)
    parts = ("train", "val", "test")

    errors, warnings, summaries, records = [], [], {}, {}
    review_items = []
    source_names = []

    locations = {}

    for index, raw_dir in enumerate(raw_dirs):
        name = f"src{index}_{raw_dir.name}"
        source_names.append(name)
        locations[name] = (raw_dir / "images", raw_dir / "labels")

    for part in parts:
        locations[part] = (split / "images"/ part, split / "labels" / part,)

    for name, (images_dir, labels_dir) in locations.items():
        counts = Counter()
        object_counts = Counter()
        groups = set()
        items = {}

        try:
            images = image_files(images_dir)
        except FileNotFoundError:
            errors.append(f"{name}: hiányzó mappa (kép) {images_dir}")
            images = []
        if not images:
            errors.append(f"{name}: nincs kép")

        if not labels_dir.is_dir():
            errors.append(f"{name}: hiányzik a címke mappa {labels_dir}")

        stems = Counter()
        for p in images:
            stems[p.stem] += 1
        for stem, count in stems.items():
            if count > 1:
                errors.append(f"{name}: nem egyértelmű file {stem}")

        for image in images:
            error_start = len(errors)
            warning_start = len(warnings)
            groups.add(group_id(image))

            size = None
            boxes = None

            try:
                with Image.open(image) as im:
                    im.load()
                    size = im.size

                if name in parts and size != (image_size, image_size):
                    errors.append(f"{name}/{image.name}: nem lehetséges file méret {size}")
            except (OSError, ValueError) as exc:
                errors.append(f"{name}/{image.name}: nem olvasható kép: {exc}")

            label = labels_dir / f"{image.stem}.txt"

            try:
                boxes = read_labels(label, check_bounds=False)
                for box in boxes:
                    class_id = str(box[0] + 1)
                    counts[class_id] += 1
                object_counts[len(boxes)] += 1

                if len(boxes) != 2:
                    warnings.append(
                        f"{name}/{image.name}: "
                        f"{len(boxes)} dice instead of 2"
                    )

                #kulon ell a kephataron tulnyulo kereteket
                read_labels(label)
            except (OSError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
            try:
                image_hash = digest(image)
            except OSError as exc:
                image_hash = None
                errors.append(f"{name}/{image.name}: nem lehet hashelni: {exc}")

            items[image.name] = {
                "image_hash": image_hash,
                "size": size,
                "boxes": boxes,
            }

            issues = (errors[error_start:]+ warnings[warning_start:])
            if issues:
                review_items.append({
                    "split": name,
                    "filename": image.name,
                    "group": group_id(image),
                    "issues": issues,
                })

        for label in labels_dir.glob("*.txt"):
            if label.stem not in stems:
                errors.append(f"{name}: orphan label {label.name}")

        values_dict = {}
        for value in range(1, 7):
            key = str(value)
            values_dict[key] = counts[key]

        summaries[name] = {
            "images": len(images),
            "groups": len(groups),
            "dice": sum(counts.values()),
            "values": values_dict,
            "dice_per_image": dict(sorted(object_counts.items())),
        }
        for value in range(1, 7):
            if not counts[str(value)]:
                warnings.append(f"{name}: value {value} absent")

        records[name] = items

    #eredeti kép es a valtozatai ne kerüljenek külön halmazokba
    for left, right in (
            ("train", "val"),
            ("train", "test"),
            ("val", "test"),):
        left_groups = set()
        for p in records[left]:
            left_groups.add(group_id(p))

        right_groups = set()
        for p in records[right]:
            right_groups.add(group_id(p))

        overlap = left_groups.intersection(right_groups)
        if overlap:
            errors.append(
                f"{left}/{right}: shared groups {sorted(overlap)}"
            )
        left_hashes = {
            item["image_hash"]
            for item in records[left].values()
            if item["image_hash"] is not None
        }
        right_hashes = {
            item["image_hash"]
            for item in records[right].values()
            if item["image_hash"] is not None
        }
        duplicate_hashes = left_hashes & right_hashes
        if duplicate_hashes:
            errors.append( f"{left}/{right}: "
                f"{len(duplicate_hashes)} identical image hashes")
    expected = {}
    for index, name in enumerate(source_names):
        for filename, item in records[name].items():
            expected[f"src{index}_{filename}"] = item

    membership = defaultdict(list)
    for part in parts:
        for filename, item in records[part].items():
            membership[filename].append(part)
            original = expected.get(filename)

            if original is None:
                errors.append(f"{part}: unknown image {filename}")
                continue

            if (original["size"] is None or original["boxes"] is None or item["boxes"] is None):
                continue

            width, height = original["size"]
            scale = min(image_size / width, image_size / height)

            new_width = round(width * scale)
            new_height = round(height * scale)
            pad_x = (image_size - new_width) // 2
            pad_y = (image_size - new_height) // 2

            expected_boxes = []

            for cls, cx, cy, w, h in original["boxes"]:
                expected_boxes.append((
                    cls,
                    (cx * new_width + pad_x) / image_size,
                    (cy * new_height + pad_y) / image_size,
                    w * new_width / image_size,
                    h * new_height / image_size,
                ))

            expected_boxes.sort()
            actual_boxes = sorted(item["boxes"])

            same = len(expected_boxes) == len(actual_boxes)

            if same:
                for expected_box, actual_box in zip(
                        expected_boxes, actual_boxes):
                    if expected_box[0] != actual_box[0]:
                        same = False
                        break

                    if any(
                            abs(a - b) > 1e-6
                            for a, b in zip(expected_box[1:], actual_box[1:])
                    ):
                        same = False
                        break

            if not same:
                errors.append(f"{part}/{filename}: ""labels differ from letterboxed source")

    for filename in expected:
        if len(membership[filename]) != 1:
            errors.append(
                f"{filename}: expected exactly one split, "
                f"got {membership[filename]}"
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_directories": [str(p.resolve()) for p in raw_dirs],
        "split_directory": str(split.resolve()),
        "summary": summaries,
        "errors": errors,
        "warnings": warnings,
        "review_items": review_items,
        "limitations": (
            "A fájlnévcsoportok és a bájt-hashek nem észlelik a közel azonos (majdnem duplikált) képeket. Az átméretezett képek pixeleit a rendszer nem veti össze a forrásképek pixeleivel. A szemantikai címkék helyessége vizuális ellenőrzést igényel."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, nargs="+", default=[ROOT/"data/dice_detection_upper", ROOT/"data/my_pictures"])
    parser.add_argument('--split', type=Path, default=ROOT/'data/dice_yolo')
    parser.add_argument("--output", type=Path, default=ROOT/"reports/data_audit")
    args = parser.parse_args()
    result = audit(args.raw, args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Adatellenőrzési eredmények', '', '| Halmaz | Kép | Csoport | Kocka | 1 | 2 | 3 | 4 | 5 | 6 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, s in result['summary'].items():
        lines.append('| '+ ' | '.join(map(str, [name, s['images'], s['groups'], s['dice'], *s['values'].values()]))+' |')
    lines += ['', f"Hibák: {len(result['errors'])}. Figyelmeztetések: {len(result['warnings'])}.", '',
              'Az osztályszámok az átalakított képek címkéit is tartalmazzák, nem független dobások számai.', '',
              'A fájlnév- és bájtszintű ellenőrzés nem zárja ki a közel azonos sorozatképeket. A címkék tartalmi helyessége vizuális ellenőrzést igényel.', '']
    lines += ['- '+e for e in result['errors']+result['warnings']]
    (args.output/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(result['summary'], indent=2))
    print(f"Errors: {len(result['errors'])}; warnings: {len(result['warnings'])}")
    return bool(result['errors'])


if __name__ == '__main__':
    raise SystemExit(main())
