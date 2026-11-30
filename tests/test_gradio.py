import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import app_gradio  # noqa: E402


def test_example_image_is_tagged_with_badges():
    head, table = app_gradio.run(Image.open(ROOT / "app" / "examples" / "red-tshirt.jpg"))
    assert re.search(r"\d of 6 tags auto-tagged", head)
    assert table.count("Auto-tagged") + table.count("Needs review") == 6


def test_no_image_gives_empty_output():
    assert app_gradio.run(None) == ("", "")
