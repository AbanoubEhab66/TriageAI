"""TriageAI support-operations interface, connected to the real calibrated model (no mock).

Run from the project root:  streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
from predictor import UnsupportedLanguageError, analyze_ticket, load_classifier  # noqa: E402

st.set_page_config(page_title="TriageAI · Support Operations", page_icon="✦", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Loading the model...")
def get_classifier():
    return load_classifier()


def load_examples():
    path = APP_DIR / "examples.json"
    if not path.exists():
        return {}
    return {e["title"]: e for e in json.loads(path.read_text(encoding="utf-8"))}


EXAMPLES = load_examples()

for key, default in {"ticket_subject": "", "ticket_body": "", "last_result": None, "last_ticket": None, "show_dev": False, "ui_theme": "Light"}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Theme is controlled in-app so custom CSS follows it regardless of Streamlit's menu theme.
css = (APP_DIR / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
if st.session_state.ui_theme == "Dark":
    dark_css = (APP_DIR / "dark.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{dark_css}</style>", unsafe_allow_html=True)

try:
    classifier = get_classifier()
except FileNotFoundError as exc:
    st.error(f"Model or configuration file not found: {exc}. Expected artifacts/final_model.joblib, artifacts/label_classes.json "
             "and config/routing_config.json in the project folder (see SETUP_GUIDE_AR.md).")
    st.stop()
except (OSError, ValueError, KeyError) as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()
threshold, labels = classifier.router.threshold, classifier.labels

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">✦</div><div><div class="brand-title">TriageAI</div><div class="brand-sub">SUPPORT INTELLIGENCE</div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-kicker">WORKSPACE</div><div class="nav-active">◈ &nbsp; Ticket intelligence <span>01</span></div><div class="nav-secondary">◇ &nbsp; Routing decisions</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-kicker">WORKFLOW</div><div class="sidebar-flow"><span>01</span> Capture request<br><span>02</span> Analyze content<br><span>03</span> Decide routing</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-kicker">APPEARANCE</div>', unsafe_allow_html=True)
    st.radio("Color theme", ["Light", "Dark"], key="ui_theme", horizontal=True, label_visibility="collapsed", help="Switch the full application theme.")
    with st.expander("Developer tools", expanded=False):
        st.toggle("Show model details", key="show_dev", help="Technical details are hidden by default.")
        if st.session_state.show_dev:
            cfg = classifier.config
            st.caption(f"Model: {cfg.get('model_run', 'n/a')} + {cfg.get('calibration_method', 'n/a')} calibration")
            st.caption(f"Routing threshold: {threshold:.0%} · {len(labels)} departments · split {str(cfg.get('split_sha256', 'n/a'))[:8]}")

st.markdown('''<div class="topline"><span><i></i> SUPPORT OPERATIONS / INTELLIGENT TRIAGE</span><span class="topline-right">WORKSPACE &nbsp; / &nbsp; 01</span></div>
<div class="hero-v2"><div class="hero-content"><div class="hero-eyebrow">✦ &nbsp; PROTOTYPE · SUPPORT TICKET TRIAGE</div>
<h1>Make every ticket<br><em>find its direction.</em></h1>
<p>Turn incoming requests into confidence-aware routing decisions, with human review when the model is not sure.</p>
<div class="hero-tags"><span>10 support departments</span><span>Confidence-aware routing</span><span>Human oversight</span></div></div>
<div class="hero-art" aria-hidden="true"><div class="orbit orbit-one"></div><div class="orbit orbit-two"></div><div class="orbit-core">✦</div><div class="orbit-chip chip-one">✧ &nbsp; CLASSIFY</div><div class="orbit-chip chip-two">↗ &nbsp; ROUTE</div></div></div>''', unsafe_allow_html=True)

st.markdown('''<div class="section-head"><div><div class="section-kicker">01 &nbsp; / &nbsp; INCOMING REQUEST</div><h2>Ticket workspace</h2><p>Enter a customer request. The system determines the department — no manual selection needed.</p></div><div class="step-pill">● &nbsp; READY TO ANALYZE</div></div>''', unsafe_allow_html=True)

if EXAMPLES:
    with st.expander("✧  Demo lab · Load a validation ticket", expanded=False):
        st.caption("Real tickets from the validation set (never the test set), chosen with a fixed random seed. This does not select a department.")
        sample_col, load_col = st.columns([3, 1], vertical_alignment="bottom")
        with sample_col:
            sample = st.selectbox("Sample ticket", ["Choose a ticket..."] + list(EXAMPLES), label_visibility="collapsed")
        with load_col:
            if st.button("Load example", use_container_width=True, disabled=sample == "Choose a ticket..."):
                st.session_state.ticket_subject, st.session_state.ticket_body = EXAMPLES[sample]["subject"], EXAMPLES[sample]["body"]
                st.session_state.last_result = None
                st.session_state.last_ticket = None
                st.rerun()
        if st.session_state.show_dev and sample != "Choose a ticket...":
            e = EXAMPLES[sample]
            st.caption(f"Dataset label: {e['validation_label']} · model prediction: {e['model_prediction']} ({e['confidence']:.0%})")

with st.form("ticket_form", clear_on_submit=False):
    st.markdown('<div class="form-head"><span class="form-icon">✉</span><div><strong>New support request</strong><small>Customer message · English text only</small></div><span class="form-badge">INPUT</span></div>', unsafe_allow_html=True)
    st.text_input("Ticket subject", key="ticket_subject", placeholder="e.g. Unexpected charge on my subscription")
    st.text_area("Ticket body", key="ticket_body", height=164, placeholder="Describe the issue in your own words. Include relevant details so the request can be classified...")
    st.caption("Enter a subject, a message, or both. Both fields cannot be empty.")
    submitted = st.form_submit_button("✦   Submit & Analyze Ticket", type="primary", use_container_width=True)

if submitted:
    st.session_state.last_result = None
    st.session_state.last_ticket = None
    try:
        result = analyze_ticket(classifier, st.session_state.ticket_subject, st.session_state.ticket_body)
        st.session_state.last_result = result
        st.session_state.last_ticket = (st.session_state.ticket_subject, st.session_state.ticket_body)
    except UnsupportedLanguageError:
        st.warning("Arabic input is not supported. Please enter your ticket in English.")
    except ValueError as exc:
        if not (st.session_state.ticket_subject or "").strip() and not (st.session_state.ticket_body or "").strip():
            st.warning("Please enter a ticket subject or description to continue.")
        else:
            st.error(f"Ticket could not be analyzed: {exc}")
    except (OSError, KeyError, TypeError):
        st.error("The prediction service is temporarily unavailable. Please check the application configuration.")
    except Exception:
        st.error("An unexpected prediction error occurred. Please try again.")

st.markdown('''<div class="flow-strip"><div><span>01</span><b>Request received</b></div><div class="flow-arrow">→</div><div><span>02</span><b>Content analyzed</b></div><div class="flow-arrow">→</div><div><span>03</span><b>Routing decision</b></div></div>''', unsafe_allow_html=True)

st.markdown('''<div class="section-head results-head"><div><div class="section-kicker">02 &nbsp; / &nbsp; ROUTING INTELLIGENCE</div><h2>Analysis outcome</h2><p>Department recommendation and the corresponding routing decision.</p></div></div>''', unsafe_allow_html=True)
result = st.session_state.last_result
if result:
    status = result["routing_status"]
    dept = escape(result["predicted_department"])
    confidence = float(result["confidence"])
    thr = float(result.get("threshold", threshold))
    status_title = "Ready for automatic routing" if status == "AUTO" else "Human review required"
    status_class = "auto" if status == "AUTO" else "review"
    status_icon = "✓" if status == "AUTO" else "!"
    banner_text = ("The ticket has been classified and is ready for routing to " + dept + "." if status == "AUTO"
                   else "This ticket should be reviewed by a support agent before routing.")
    st.markdown(f'''<div class="result-banner {status_class}"><div class="result-banner-icon">{status_icon}</div><div><div class="result-banner-kicker">ROUTING DECISION</div><h3>{status_title}</h3><p>{banner_text}</p></div><div class="result-status">{status}</div></div>''', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.5, 1, 1], gap="medium")
    with col1:
        st.markdown(f'<div class="stat-card"><div class="stat-label">PREDICTED DEPARTMENT</div><div class="stat-main department">{dept}</div><div class="stat-foot">Selected from 10 departments</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-card"><div class="stat-label">MODEL CONFIDENCE</div><div class="stat-main">{confidence:.0%}</div><div class="stat-bar"><span style="width:{confidence * 100:.0f}%"></span></div><div class="stat-foot">Estimated chance that this prediction is correct · a model output, not a guarantee</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-card"><div class="stat-label">ROUTING STATUS</div><div class="stat-main status-value {status_class}">{status}</div><div class="stat-foot">AUTO when confidence is at least {thr:.0%}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown('<div class="detail-title">✧ &nbsp; Top department suggestions</div>', unsafe_allow_html=True)
        for rank, item in enumerate(result.get("top_3", result["top_2"]), start=1):
            name = escape(item["department"])
            score = float(item["score"])
            st.markdown(f'<div class="candidate"><div class="candidate-top"><span><b>{rank:02d}</b> &nbsp; {name}</span><strong>{score:.0%}</strong></div><div class="candidate-track"><span style="width:{score*100:.0f}%"></span></div></div>', unsafe_allow_html=True)
        st.caption("The three most plausible departments, ordered by the model. Shown to help the reviewer; the AUTO / REVIEW decision uses the confidence above.")
    with right:
        st.markdown('<div class="detail-title">◈ &nbsp; Decision explanation</div>', unsafe_allow_html=True)
        if status == "AUTO":
            st.success(f"Confidence {confidence:.0%} meets the routing threshold of {thr:.0%}. This ticket is eligible for automatic routing.")
        else:
            st.warning(f"Confidence {confidence:.0%} is below the routing threshold of {thr:.0%}. A human review is required.")
        st.info("This prototype does not send or assign tickets to any external support system.")
    if st.session_state.show_dev:
        with st.expander("Developer · Raw model response"):
            st.json(result)
else:
    st.markdown('''<div class="empty-result"><div class="empty-symbol">✧</div><h3>Clarity starts with a ticket.</h3><p>Submit a customer request above to see its department, confidence, and routing decision.</p><div class="empty-mini">NO ANALYSIS YET</div></div>''', unsafe_allow_html=True)

st.markdown('''<div class="footer-note"><span>✦ &nbsp; TRIAGEAI / SUPPORT OPERATIONS</span><span>Confidence is a model output, not a guarantee of correctness. The dataset may not represent all real-world support tickets.</span></div>''', unsafe_allow_html=True)
