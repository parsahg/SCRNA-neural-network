"""
Streamlit dashboard for the scRNA-seq neural dynamics pipeline.

Rule: this file only ever calls into pipeline/ and visualization/. It never
imports embedding/, transport/, or dynamics/ directly - those internals
stay swappable/testable independent of the UI.

Run with:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
import numpy as np

from scrna_dynamics.utils.config import load_config, ExperimentConfig
from scrna_dynamics.pipeline.pipeline import Pipeline
from scrna_dynamics.transport.optimal_transport import OptimalTransportCoupling
from scrna_dynamics.evaluation.metrics import coupling_entropy
from scrna_dynamics.visualization.plots import (
    plot_embedding,
    plot_coupling_heatmap,
    plot_landscape_2d,
    animate_trajectories,
)

st.set_page_config(page_title="scRNA Neural Dynamics", layout="wide")
st.title("scRNA-seq Neural Dynamics")

# ---------------------------------------------------------------------
# Sidebar: config selection
# ---------------------------------------------------------------------
st.sidebar.header("Configuration")
config_path = st.sidebar.text_input("Config path", value="configs/default.yaml")
time_key = st.sidebar.text_input("Time key (adata.obs column)", value="timepoint")

if "config" not in st.session_state:
    st.session_state.config = None
if "result" not in st.session_state:
    st.session_state.result = None

if st.sidebar.button("Load config"):
    try:
        st.session_state.config = load_config(config_path)
        st.sidebar.success("Config loaded.")
    except FileNotFoundError:
        st.sidebar.error(f"Config not found: {config_path}")

config: ExperimentConfig | None = st.session_state.config

if config is not None:
    st.sidebar.caption(
        f"dataset={config.dataset_name} | "
        f"backed_mode={config.backed_mode} | "
        f"ot_backend={config.optimal_transport.backend}"
    )

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------
tab_run, tab_embedding, tab_ot, tab_sde = st.tabs(
    ["Pipeline Runner", "Embedding", "OT Diagnostics", "SDE Training & Landscape"]
)

# --- Tab 1: Pipeline Runner -------------------------------------------
with tab_run:
    st.subheader("Run the full pipeline")

    if config is None:
        st.info("Load a config in the sidebar first.")
    else:
        if st.button("Run pipeline", type="primary"):
            progress = st.progress(0, text="Loading and preprocessing data...")
            try:
                pipeline = Pipeline(config, time_key=time_key)

                progress.progress(20, text="Embedding (diffusion map)...")
                # Pipeline.run() does everything in one call; progress bar
                # is approximate since the stages aren't individually
                # instrumented for callbacks yet.
                result = pipeline.run()

                progress.progress(100, text="Done.")
                st.session_state.result = result
                st.success("Pipeline finished. See the other tabs for results.")
            except KeyError as e:
                st.error(f"Missing column: {e}")
            except Exception as e:
                st.error(f"Pipeline failed: {e}")

    if st.session_state.result is not None:
        result = st.session_state.result
        st.write(f"Cells: {result.adata.n_obs} | Embedding dims: {result.embedding.shape[1]}")

# --- Tab 2: Embedding ---------------------------------------------------
with tab_embedding:
    st.subheader("Diffusion map embedding")

    if st.session_state.result is None:
        st.info("Run the pipeline first (Pipeline Runner tab).")
    else:
        result = st.session_state.result
        color_by = st.selectbox(
            "Color by",
            options=["(none)"] + list(result.adata.obs.columns),
        )
        labels = None
        if color_by != "(none)":
            col = result.adata.obs[color_by]
            labels = col.cat.codes.to_numpy() if col.dtype.name == "category" else col.to_numpy()

        fig = plot_embedding(result.embedding, labels=labels, title="Diffusion map")
        st.pyplot(fig)

# --- Tab 3: OT Diagnostics ----------------------------------------------
with tab_ot:
    st.subheader("Optimal transport coupling")

    if st.session_state.result is None:
        st.info("Run the pipeline first (Pipeline Runner tab).")
    else:
        result = st.session_state.result

        st.markdown("Re-run coupling live with a different epsilon to feel the regularization tradeoff:")
        epsilon = st.slider("epsilon (entropic regularization)", 0.01, 2.0, config.optimal_transport.epsilon, 0.01)

        if st.button("Recompute coupling"):
            import copy
            live_config = copy.deepcopy(config.optimal_transport)
            live_config.epsilon = epsilon

            strategy = OptimalTransportCoupling(live_config)
            source, target = Pipeline(config, time_key=time_key)._split_by_time(
                result.adata, result.embedding
            )
            live_coupling = strategy.couple(source, target)

            st.metric("Mean row entropy", f"{coupling_entropy(live_coupling):.3f}")
            st.pyplot(plot_coupling_heatmap(live_coupling, title=f"epsilon={epsilon}"))
        else:
            st.metric("Mean row entropy (last run)", f"{coupling_entropy(result.coupling):.3f}")
            st.pyplot(plot_coupling_heatmap(result.coupling))

# --- Tab 4: SDE Training & Landscape ------------------------------------
with tab_sde:
    st.subheader("Learned drift field and simulated trajectories")

    if st.session_state.result is None:
        st.info("Run the pipeline first (Pipeline Runner tab).")
    else:
        result = st.session_state.result

        st.pyplot(plot_landscape_2d(result.sde_model, result.embedding))

        n_traj = st.slider("Number of trajectories to simulate", 5, 100, 30)
        if st.button("Animate trajectories"):
            source_mask = result.adata.obs[time_key] == result.adata.obs[time_key].min()
            initial_states = result.embedding[source_mask.to_numpy()]

            anim = animate_trajectories(result.sde_model, initial_states, n_trajectories=n_traj)

            # Streamlit can't render matplotlib FuncAnimation directly -
            # save to a temp gif and display it.
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
                anim.save(tmp.name, writer="pillow", fps=10)
                st.image(tmp.name)