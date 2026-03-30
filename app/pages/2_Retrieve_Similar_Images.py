from io import BytesIO
from pathlib import Path
import sys

import streamlit as st
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from image_retrieval.retrieval import ImageRetrievalPipeline

DEFAULT_CHECKPOINT = REPO_ROOT / "artifacts/checkpoints/best_model.pth"
DEFAULT_INDEX = REPO_ROOT / "artifacts/retrieval/faiss.index"
DEFAULT_METADATA = REPO_ROOT / "artifacts/retrieval/metadata.json"


def _resolve_image_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


@st.cache_resource
def _load_pipeline(checkpoint: str, index: str, metadata: str) -> ImageRetrievalPipeline:
    return ImageRetrievalPipeline.from_artifacts(
        checkpoint_path=checkpoint,
        index_path=index,
        metadata_path=metadata,
    )

st.title("Page 2: Retrieve Similar Images")
st.write("Generate query embedding, search FAISS, and display top-k similar images.")

missing = [
    path
    for path in [DEFAULT_CHECKPOINT, DEFAULT_INDEX, DEFAULT_METADATA]
    if not path.exists()
]
if missing:
    st.error("Missing required artifacts. Run training and index build first.")
    for path in missing:
        st.write(f"- Missing: `{path.relative_to(REPO_ROOT)}`")
    st.stop()

if "query_image_bytes" not in st.session_state:
    st.info("No uploaded image found. Please upload one on Page 1 first.")
    st.stop()

query_image = Image.open(BytesIO(st.session_state["query_image_bytes"])).convert("RGB")
top_k = st.slider("Top-k results", min_value=1, max_value=10, value=5)

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Query Image")
    st.image(query_image, caption=st.session_state.get("query_image_name", "Uploaded image"), width=320)
with col2:
    if st.button("Retrieve Similar Images", type="primary"):
        pipeline = _load_pipeline(DEFAULT_CHECKPOINT, DEFAULT_INDEX, DEFAULT_METADATA)
        st.session_state["retrieval_results"] = pipeline.search(query_image, top_k=top_k)

results = st.session_state.get("retrieval_results", [])
if results:
    st.subheader("Retrieved Results")
    columns = st.columns(min(top_k, 5))
    for rank, result in enumerate(results, start=1):
        image_path = _resolve_image_path(result["path"])
        column = columns[(rank - 1) % len(columns)]
        with column:
            if image_path.exists():
                st.image(str(image_path), caption=f"#{rank} {result['label_name']}", use_container_width=True)
            else:
                st.warning(f"Missing image: {result['path']}")
            st.caption(f"Score: {result['score']:.4f}")
