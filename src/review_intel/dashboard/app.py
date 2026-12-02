import os
import tempfile
from pathlib import Path

import plotly.express as px
import streamlit as st

from review_intel.config import CONFIG_ENV_VAR, load_settings
from review_intel.dashboard.views import (
    PRIORITY_ORDER,
    aspect_frame,
    authenticity_frame,
    complaints_frame,
    reviews_frame,
)
from review_intel.data_io import load_reviews
from review_intel.factory import build_pipeline
from review_intel.pipeline import ReviewIntelligencePipeline
from review_intel.schemas import IntelligenceReport, ReviewInput

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DATA = PROJECT_ROOT / "data" / "samples" / "reviews.csv"
SENTIMENT_COLORS = {"positive": "#2e7d32", "neutral": "#9e9e9e", "negative": "#c62828"}
AUTHENTICITY_COLORS = {"genuine": "#2e7d32", "fake": "#ef6c00", "ai_generated": "#6a1b9a"}

st.set_page_config(page_title="Review Intelligence", page_icon=":bar_chart:", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_pipeline(config_path: str) -> ReviewIntelligencePipeline:
    return build_pipeline(load_settings(config_path or None))


def upload_directory() -> Path:
    if "upload_dir" not in st.session_state:
        st.session_state["upload_dir"] = tempfile.mkdtemp(prefix="review-intel-ui-")
    return Path(st.session_state["upload_dir"])


def save_upload(upload, name: str) -> str | None:
    if upload is None:
        return None
    target = upload_directory() / f"{name}{Path(upload.name).suffix.lower()}"
    target.write_bytes(upload.getvalue())
    return str(target)


def collect_reviews(source: str) -> list[ReviewInput]:
    if source == "Sample dataset":
        st.caption(f"Using {SAMPLE_DATA.relative_to(PROJECT_ROOT)}")
        return load_reviews(SAMPLE_DATA)

    if source == "Upload file":
        uploaded = st.file_uploader("Reviews file", type=["csv", "json", "jsonl"])
        st.caption(
            "Columns: review_id, product_id, text, rating, reviewer_id, audio_path, image_path"
        )
        if uploaded is None:
            return []
        path = upload_directory() / f"batch{Path(uploaded.name).suffix.lower()}"
        path.write_bytes(uploaded.getvalue())
        return load_reviews(path)

    with st.form("single_review"):
        left, right = st.columns(2)
        product_id = left.text_input("Product ID", value="general")
        rating = right.slider("Rating", min_value=1, max_value=5, value=3)
        text = st.text_area("Review text")
        audio = left.file_uploader("Voice review", type=["wav", "mp3", "flac", "ogg", "m4a"])
        image = right.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"])
        submitted = st.form_submit_button("Add review")
    if submitted:
        try:
            st.session_state["single_review"] = ReviewInput(
                review_id="single-1",
                product_id=product_id or "general",
                text=text or None,
                rating=rating,
                audio_path=save_upload(audio, "voice"),
                image_path=save_upload(image, "photo"),
            )
        except ValueError as exc:
            st.error(str(exc))
    review = st.session_state.get("single_review")
    return [review] if review else []


def render_overview(report: IntelligenceReport) -> None:
    summary = report.summary
    cols = st.columns(5)
    cols[0].metric("Reviews", summary.total_reviews)
    cols[1].metric("Genuine", summary.genuine)
    cols[2].metric("Fake", summary.fake)
    cols[3].metric("AI-generated", summary.ai_generated)
    cols[4].metric("Complaint issues", len(report.complaints))

    left, right = st.columns(2)
    sentiment = summary.sentiment_distribution
    left.plotly_chart(
        px.pie(
            names=list(sentiment),
            values=list(sentiment.values()),
            color=list(sentiment),
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.45,
            title="Sentiment of genuine reviews",
        ),
        use_container_width=True,
    )
    right.plotly_chart(
        px.bar(
            authenticity_frame(report),
            x="label",
            y="reviews",
            color="label",
            color_discrete_map=AUTHENTICITY_COLORS,
            title="Authenticity screening",
        ),
        use_container_width=True,
    )

    aspects = aspect_frame(report)
    if not aspects.empty:
        st.plotly_chart(
            px.bar(
                aspects,
                x="aspect",
                y="mentions",
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                barmode="stack",
                title="Aspect-based sentiment",
            ),
            use_container_width=True,
        )


def render_advertisements(report: IntelligenceReport) -> None:
    if not report.advertisements:
        st.info("No genuine positive reviews to build advertisements from.")
        return
    for ad in report.advertisements:
        with st.container(border=True):
            st.caption(ad.product_id)
            st.subheader(ad.headline)
            st.markdown(f"**{ad.tagline}**")
            st.write(ad.body)
            for highlight in ad.highlights:
                st.markdown(f"- {highlight}")
            for quote in ad.testimonials:
                st.markdown(f"> {quote}")


def render_complaints(report: IntelligenceReport) -> None:
    if not report.complaints:
        st.success("No genuine complaints detected.")
        return
    frame = complaints_frame(report)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.bar(
            frame,
            x="severity",
            y="aspect",
            color="priority",
            orientation="h",
            category_orders={"priority": PRIORITY_ORDER},
            hover_data=["product_id", "grievances"],
            title="Complaint severity",
        ),
        use_container_width=True,
    )
    for issue in report.complaints:
        title = f"{issue.priority.value.upper()} | {issue.product_id} / {issue.aspect}"
        with st.expander(f"{title} - {issue.grievance_count} grievances"):
            st.markdown("**Recommended measures**")
            for measure in issue.recommended_measures:
                st.markdown(f"- {measure}")
            st.markdown("**Sample complaints**")
            for sample in issue.sample_complaints:
                st.markdown(f"> {sample}")


def main() -> None:
    st.title("Customer Review Intelligence")
    st.caption(
        "Fake and AI-generated review screening, aspect-based sentiment, "
        "ad generation and complaint prioritization"
    )
    with st.sidebar:
        st.header("Settings")
        config_path = st.text_input("Config file", value=os.getenv(CONFIG_ENV_VAR, ""))
        source = st.radio("Input", ["Sample dataset", "Upload file", "Single review"])

    reviews = collect_reviews(source)
    if reviews and st.button(f"Analyze {len(reviews)} review(s)", type="primary"):
        with st.spinner("Analyzing reviews..."):
            st.session_state["report"] = get_pipeline(config_path).run(reviews)

    report: IntelligenceReport | None = st.session_state.get("report")
    if report is None:
        st.info("Choose an input source and run the analysis.")
        return

    overview, ads, complaints, details = st.tabs(
        ["Overview", "Advertisements", "Complaints", "Reviews"]
    )
    with overview:
        render_overview(report)
    with ads:
        render_advertisements(report)
    with complaints:
        render_complaints(report)
    with details:
        st.dataframe(reviews_frame(report), use_container_width=True, hide_index=True)
        st.download_button(
            "Download report (JSON)",
            data=report.model_dump_json(indent=2),
            file_name="review_intelligence_report.json",
            mime="application/json",
        )


main()
