"""Smoke test of app/app.py WITHOUT Streamlit installed: Streamlit is replaced by a recording stub.
It checks that the script runs end to end with the real model, that the result dictionary reaches the screen and that the
error paths (empty input, Arabic text, missing model) behave. It does not check the visual layout: open the app for that."""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "app.py"
MODEL = ROOT / "artifacts" / "final_model.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="final model not built yet")


class SessionState(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


def run_app(subject="", body="", submitted=True, hide_model=False):
    st = MagicMock()
    st.session_state = SessionState(ticket_subject=subject, ticket_body=body, last_result=None, last_ticket=None, show_dev=False, ui_theme="Light")
    st.cache_resource = lambda *a, **k: (lambda f: f)
    st.columns = lambda spec, **k: [MagicMock() for _ in (spec if isinstance(spec, (list, tuple)) else range(spec))]
    st.form_submit_button.return_value = submitted
    st.button.return_value = False
    st.selectbox.return_value = "Choose a ticket..."
    st.stop.side_effect = SystemExit
    sys.modules["streamlit"] = st
    for mod in ("predictor",):
        sys.modules.pop(mod, None)
    sys.path.insert(0, str(ROOT / "app"))
    try:
        import predictor
        if hide_model:
            predictor.MODEL_PATH = ROOT / "artifacts" / "does_not_exist.joblib"
            real = predictor.load_classifier
            predictor.load_classifier = lambda: real(model_path=ROOT / "artifacts" / "does_not_exist.joblib")
        try:
            exec(compile(APP.read_text(encoding="utf-8"), str(APP), "exec"), {"__name__": "__main__", "__file__": str(APP)})
        except SystemExit:
            pass
    finally:
        sys.path.remove(str(ROOT / "app")); sys.modules.pop("streamlit", None); sys.modules.pop("predictor", None)
    return st


def test_valid_ticket_reaches_the_screen_with_the_real_model():
    st = run_app("Payment failed", "I tried to purchase the subscription but my payment was declined and I was charged twice.")
    res = st.session_state["last_result"]
    assert res and res["mode"] == "MODEL" and res["routing_status"] in ("AUTO", "REVIEW") and len(res["top_2"]) == 2
    st.error.assert_not_called()


def test_subject_only_and_body_only_are_accepted():
    for subject, body in (("Server is down", ""), ("", "I cannot log in to my account after the password change")):
        assert run_app(subject, body).session_state["last_result"] is not None


def test_empty_input_shows_a_warning_and_no_result():
    st = run_app("   ", "")
    assert st.session_state["last_result"] is None
    assert any("subject or description" in str(c) for c in st.warning.call_args_list)


def test_arabic_input_is_rejected_politely():
    st = run_app("مشكلة في الدفع", "لا أستطيع تسجيل الدخول")
    assert st.session_state["last_result"] is None
    assert any("Arabic" in str(c) for c in st.warning.call_args_list)


def test_missing_model_shows_an_error_and_stops():
    st = run_app("Payment failed", "declined", hide_model=True)
    assert st.error.called and st.session_state["last_result"] is None
