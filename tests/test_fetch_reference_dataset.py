import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from tools import fetch_reference_dataset as fetcher


class FakeResponse:
    def __init__(self, payload):
        self.payload = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        return self.payload.read(size)


class FetchReferenceDatasetTests(unittest.TestCase):
    def test_sources_cover_multiple_resolution_classes_and_have_licenses(self):
        classes = {item["resolution_class"] for item in fetcher.SOURCES}
        self.assertTrue({"1080p", "1080p-class", "1440p", "high-resolution-4k-class"}.issubset(classes))
        for source in fetcher.SOURCES:
            self.assertTrue(source["page"].startswith("https://commons.wikimedia.org/wiki/File:"))
            self.assertTrue(source["license"])
            self.assertTrue(source["creator"])

    def test_download_validates_image_and_records_checksum(self):
        memory = io.BytesIO()
        Image.new("RGB", (640, 512), (80, 120, 160)).save(memory, format="PNG")
        fake = FakeResponse(memory.getvalue())
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(fetcher.urllib.request, "urlopen", return_value=fake):
                result = fetcher._download_one(fetcher.SOURCES[0], Path(folder), force=True)
            self.assertEqual(result["status"], "downloaded")
            self.assertEqual(result["actual_dimensions"], "640x512")
            self.assertEqual(len(result["sha256"]), 64)
            self.assertTrue((Path(folder) / fetcher.SOURCES[0]["filename"]).exists())

    def test_rejects_non_image_response(self):
        with tempfile.TemporaryDirectory() as folder:
            fake = FakeResponse(b"not an image")
            with patch.object(fetcher.urllib.request, "urlopen", return_value=fake):
                result = fetcher._download_one(fetcher.SOURCES[0], Path(folder), force=True)
            self.assertEqual(result["status"], "failed")


if __name__ == "__main__":
    unittest.main()
