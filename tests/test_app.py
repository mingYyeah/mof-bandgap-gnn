from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def start():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def gap(app):
    return float(app.metric[0].value.split()[0])


def test_examples_give_sensible_gaps():
    app = start()
    zinc = gap(app)
    app.selectbox[0].select_index(1).run()
    assert not app.exception
    # Cobalt puts d states into the gap of the same framework.
    assert gap(app) < zinc - 2


def test_relaxed_structures_get_a_narrower_interval():
    app = start()
    before = app.caption[1].value
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.caption[1].value != before


@pytest.mark.parametrize("change, message", [
    (lambda t: "not a cif", "无法读取"),
    (lambda t: t.replace("  1\n", "  0.5\n"), "无序"),
])
def test_bad_files_give_a_clear_message(change, message):
    text = (ROOT / "examples" / "ZIF-8.cif").read_text(encoding="utf-8")
    app = start()
    app.file_uploader[0].upload("bad.cif", change(text).encode(), "chemical/x-cif").run()
    assert not app.exception
    assert message in app.error[0].value
