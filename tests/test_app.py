from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_opens_and_asks_for_a_recording():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.number_input) == 6
    app.button[0].click().run()
    assert not app.exception and "voice file" in app.error[0].value
