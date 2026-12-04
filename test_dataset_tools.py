import tempfile
import unittest
from pathlib import Path

from PIL import Image

from audit_dataset import audit
from create_split import create_split
from dataset_tools import group_id, read_labels


class DatasetTests(unittest.TestCase):
    def make_sources(self, root):
        sources = []

        for source_index in range(2):
            raw = root / f"raw{source_index}"
            (raw / "images").mkdir(parents=True)
            (raw / "labels").mkdir()

            for index in range(10):
                for suffix in ("", "__fliph"):
                    name = f"{index:03d}{suffix}"
                    color = (
                        index * 20,
                        source_index * 100,
                        50,
                    )

                    Image.new(
                        "RGB", (40, 20), color
                    ).save(raw / "images" / f"{name}.png")

                    (raw / "labels" / f"{name}.txt").write_text(
                        "0 0.5 0.5 0.2 0.2\n"
                        "5 0.8 0.5 0.1 0.2\n",
                        encoding="utf-8",
                    )

            sources.append(raw)

        return sources

    def test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = Path(tmp) / "label.txt"

            label.write_text(
                "0 0.5 0.5 0.2 0.2\n"
                "5 0.8 0.8 0.1 0.1",
                encoding="utf-8",
            )

            self.assertEqual(
                [box[0] for box in read_labels(label)],
                [0, 5],
            )

            invalid_labels = [
                "",
                "6 0.5 0.5 0.2 0.2",
                "0 nan 0.5 0.2 0.2",
                "0 0.5 0.5 -0.2 0.2",
                "0 0.01 0.5 0.2 0.2",
                "0 0.5 0.5",
            ]

            for text in invalid_labels:
                label.write_text(text, encoding="utf-8")

                with self.subTest(text=text):
                    with self.assertRaises(ValueError):
                        read_labels(label)

    def test_split_and_letterbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = self.make_sources(root)
            output = root / "split"

            create_split(sources, output)

            groups = [
                {
                    group_id(p)
                    for p in (output / "images" / part).iterdir()
                }
                for part in ("train", "val", "test")
            ]

            self.assertEqual(
                [len(group) for group in groups],
                [16, 2, 2],
            )

            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])

            image = next(
                (output / "images" / "train").glob("*.png")
            )

            with Image.open(image) as im:
                self.assertEqual(im.size, (832, 832))
                self.assertEqual(im.getpixel((0, 0)), (0, 0, 0))

            label = (
                output / "labels" / "train"/ f"{image.stem}.txt"
            )

            box = read_labels(label)[0]
            self.assertEqual(box[0], 0)
            self.assertAlmostEqual(box[1], 0.5)
            self.assertAlmostEqual(box[2], 0.5)
            self.assertAlmostEqual(box[3], 0.2)
            self.assertAlmostEqual(box[4], 0.1)

            result = audit(sources, output)
            self.assertEqual(result["errors"], [])

    def test_refusal_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = self.make_sources(root)
            output = root / "split"

            create_split(sources, output)

            before = {
                p.relative_to(output): p.read_bytes()
                for p in output.rglob("*")
                if p.is_file()
            }

            with self.assertRaises(FileExistsError):
                create_split(sources, output)

            after = {
                p.relative_to(output): p.read_bytes()
                for p in output.rglob("*")
                if p.is_file()
            }

            self.assertEqual(before, after)

    def test_audit_detects_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = self.make_sources(root)
            output = root / "split"

            create_split(sources, output)

            train_image = next(
                (output / "images" / "train").glob("*.png")
            )
            val_image = next(
                (output / "images" / "val").glob("*.png")
            )
            test_image = next(
                (output / "images" / "test").glob("*.png")
            )

            val_image.write_bytes(train_image.read_bytes())

            train_label = (
                output / "labels" / "train"/ f"{train_image.stem}.txt"
            )
            train_label.write_text(
                "0 0.5 0.5 0.2 0.2\n"
                "5 0.8 0.5 0.1 0.1\n",
                encoding="utf-8",
            )

            test_label = (
                output / "labels" / "test"/ f"{test_image.stem}.txt"
            )
            test_label.unlink()

            result = audit(sources, output)
            errors = result["errors"]

            self.assertTrue(any(
                "identical image hashes" in error
                for error in errors
            ))
            self.assertTrue(any(
                "labels differ from letterboxed source" in error
                for error in errors
            ))
            self.assertTrue(any(
                test_label.name in error
                for error in errors
            ))


if __name__ == "__main__":
    unittest.main()