from streamlit.testing.v1 import AppTest


def test_example_image_is_tagged():
    at = AppTest.from_file("../app/app.py", default_timeout=120).run()
    assert not at.exception
    at.pills[0].set_value("red tshirt").run()
    assert not at.exception
    assert at.subheader[0].value.endswith("of 6 tags auto-tagged")
    badges = [m.value for m in at.main if type(m).__name__ == "Markdown" and "-badge[" in m.value]
    assert len(badges) == 6
