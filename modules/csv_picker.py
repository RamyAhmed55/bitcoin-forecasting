"""CSV intake for the landing page.

`st.file_uploader` in Streamlit uses Base Web + a native <input type="file">; a
broad global CSS reset (e.g. `* { font-family:... }`) can make that control draw
overlapping “upload” text. This module does not apply any uploader skinning.

If the browser uploader still glitches, users can load via a local file path.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import streamlit as st


def load_csv_picker() -> Optional[Tuple[bytes, str]]:
    """
    Renders the picker UI and returns (file_bytes, filename) when a file is
    ready to import; otherwise None.
    """
    st.caption("Load a Kaggle-style BTC history CSV. Modeling uses the **Close** column.")

    mode = st.radio(
        "How do you want to load the file?",
        ("Select file in the browser", "From path on this PC"),
        key="intake_mode_lp",
        horizontal=True,
    )

    if mode == "From path on this PC":
        p = st.text_input(
            "Full path to the CSV (Windows or local only)",
            key="intake_path_lp",
            placeholder=r"e.g. C:\Users\you\data\btc_kaggle.csv",
        )
        st.caption("Use this if the upload area looks glitched, or for large local files.")
        if st.button("Read file from path", type="primary", key="intake_path_btn_lp"):
            path = (p or "").strip()
            if not path:
                st.error("Please enter a file path.")
                return None
            if not os.path.isfile(path):
                st.error("That path is not a file. Check spelling and try again.")
                return None
            with open(path, "rb") as fh:
                return fh.read(), os.path.basename(path)
        return None

    # Browser upload: plain Streamlit widget, no app-level CSS over it
    f = st.file_uploader(
        "CSV file to import",
        type=["csv"],
        help="Kaggle format · resampled to daily. Max size follows Streamlit server config (set up to 1 GB in .streamlit/config.toml).",
        key="intake_file_lp",
    )
    if f is None:
        return None
    return f.getvalue(), f.name
