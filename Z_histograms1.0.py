import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import re
import io
import itertools
import warnings
import math
import json
from sklearn.mixture import GaussianMixture
from scipy.stats import gaussian_kde, mannwhitneyu, wasserstein_distance, anderson_ksamp


def calculate_stable_mode(series):
    # Force data to be strictly numeric (fixes "object array" errors)
    clean_data = pd.to_numeric(series, errors='coerce').dropna()
    
    # FAILSAFE: Skip KDE math if there are fewer than 2 particles or 0 variance
    if len(clean_data) < 2 or clean_data.std() == 0: 
        return np.nan
        
    kde = gaussian_kde(clean_data)
    x_vals = np.linspace(clean_data.min(), clean_data.max(), 1000)
    return x_vals[np.argmax(kde(x_vals))]


# --- Configuration & Styling ---
st.set_page_config(page_title="Nanoparticle Multi-Sample Web Analyzer", layout="wide")

DEFAULT_CHANNELS = {
    '488s': ('Scatter', '#808080'),
    '405': ('405 nm', '#4169E1'), # Royal Blue emission
    '488': ('488 nm', '#228B22'), # Forest Green emission
    '520': ('520 nm', '#FF4500'), # Orange-Red emission
    '640': ('640 nm', '#C71585')  # Pinkish/Medium-Violet-Red emission
}

PALETTES = {
    "Custom (Sample Colors)": None,
    "Viridis": "viridis",
    "Plasma": "plasma",
    "Pastel": "pastel",
    "Magma": "magma",
    "Coolwarm": "coolwarm",
    "Colorblind": "colorblind",
    "Inferno": "inferno",
    "Cividis": "cividis",
    "Rocket": "rocket",
    "Cubehelix": "cubehelix",
    "Tab10": "tab10",
    "Tab20": "tab20",
    "Spectral": "Spectral",
    "Set1": "Set1",
    "Set2": "Set2",
    "Set3": "Set3",
    "Deep": "deep",
    "Muted": "muted",
    "Bright": "bright",
    "Dark": "dark",
    "Dark2": "Dark2",
    "Paired": "Paired",
    "Accent": "Accent",
    "Husl": "husl"
}

# --- Sidebar: Upload & Settings ---
with st.sidebar:
    st.image("logo.png", use_container_width=True)
    st.title("Nanoparticle Histogram Analyzer")
    st.caption("Created by Daniel Gonzalez Silvera. \nImaging Facility, IRR, The University of Edinburgh.\n2026")
    
    st.header("1. Upload Data")
    uploaded_files = st.file_uploader("Drag & Drop ZetaSphere .zip files (Multiple Samples Supported)", type=["zip"], accept_multiple_files=True)
    
    st.header("2. Display Customization")
    
    # --- FIXED: Using key= binds the widgets directly to the memory ---
    force_solid = st.checkbox("Force Solid Lines (Disable Dashes)", key="saved_force_solid")
    show_grid = st.checkbox("Show Grid Lines", key="saved_show_grid")
    
    # Use 'value=' to define the default ONLY on the very first time the app is opened
    show_legend = st.checkbox("Show Legend", value=True, key="saved_show_legend")
    
    if show_legend:
        leg_opts = ["best", "upper right", "upper left", "lower right", "lower left", "center right", "center left", "upper center", "lower center"]
        legend_position = st.selectbox("Legend Position", leg_opts, key="saved_legend_position")
    else:
        legend_position = "best"
    
    palette_choice = st.selectbox("Color Palette", list(PALETTES.keys()), key="saved_palette_choice", help="Select a predefined colorset, or use your custom manual colors.")
    
    lay_opts = ["Overlay (Default)", "Facet Grid", "Ridgeline (Joyplot)", "Violin Plot"]
    multi_layout = st.radio("Multi-Sample Layout", lay_opts, key="saved_multi_layout", help="Choose how multiple active samples are displayed.")
    
    if multi_layout == "Facet Grid":
        facet_share_y = st.checkbox("Share Y-Axis across Facets", value=True, key="saved_facet_share_y", help="Keep all subplots on the exact same vertical scale.")
    else:
        facet_share_y = False
        
    style_opts = ["Both (Bar + Curve)", "Smooth Curve Only", "Histogram Only"]
    display_style = st.radio("Plot Style", style_opts, key="saved_display_style")
    
    use_kde = st.checkbox("Use Smooth KDE Curves", key="saved_use_kde", help="Enable traditional, smoothed Kernel Density curves instead of strict bin-anchored polygons.")
    
    marker_opts = ["None", "Mean", "Median", "Mode"]
    central_marker = st.radio("Draw Vertical Marker", marker_opts, key="saved_central_marker")
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        bg_color = st.color_picker("Background Color", value="#FFFFFF", key="saved_bg_color")
    with col_c2:
        axes_color = st.color_picker("Axes & Text Color", value="#000000", key="saved_axes_color")
        
    st.markdown("---")
    st.markdown("**Graph Sizing & Typography**")
    line_width = st.slider("Plot Line Thickness", min_value=0.5, max_value=5.0, value=1.5, step=0.5, key="saved_line_width")
    axes_width = st.slider("Axis Box Thickness", min_value=0.5, max_value=3.0, value=1.0, step=0.5, key="saved_axes_width")
    title_size = st.slider("Title Font Size", min_value=8, max_value=24, value=14, step=1, key="saved_title_size")
    label_size = st.slider("Axis Label & Tick Font Size", min_value=8, max_value=20, value=10, step=1, key="saved_label_size")
    legend_size = st.slider("Legend Font Size", min_value=6, max_value=16, value=10, step=1, key="saved_legend_size")

    # Invisible safe defaults to prevent NameErrors in other tabs
    min_trace_length = 1
    link_radius = 10.0

    # --- SAVE SETTINGS ---
    st.markdown("---")
    
    # We pull the current values directly from Streamlit's memory keys
    current_settings = {
        "saved_force_solid": st.session_state.get("saved_force_solid", False),
        "saved_show_grid": st.session_state.get("saved_show_grid", False),
        "saved_show_legend": st.session_state.get("saved_show_legend", True),
        "saved_legend_position": st.session_state.get("saved_legend_position", "best"),
        "saved_palette_choice": st.session_state.get("saved_palette_choice", "Custom (Sample Colors)"),
        "saved_multi_layout": st.session_state.get("saved_multi_layout", "Overlay (Default)"),
        "saved_facet_share_y": st.session_state.get("saved_facet_share_y", True),
        "saved_display_style": st.session_state.get("saved_display_style", "Both (Bar + Curve)"),
        "saved_use_kde": st.session_state.get("saved_use_kde", False),
        "saved_central_marker": st.session_state.get("saved_central_marker", "None"),
        "saved_bg_color": st.session_state.get("saved_bg_color", "#FFFFFF"),
        "saved_axes_color": st.session_state.get("saved_axes_color", "#000000"),
        "saved_line_width": st.session_state.get("saved_line_width", 1.5),
        "saved_axes_width": st.session_state.get("saved_axes_width", 1.0),
        "saved_title_size": st.session_state.get("saved_title_size", 14),
        "saved_label_size": st.session_state.get("saved_label_size", 10),
        "saved_legend_size": st.session_state.get("saved_legend_size", 10),
        "s_bin": st.session_state.get("s_bin", 10), #tab1
        "s_max": st.session_state.get("s_max", 1000), #tab1
        "s_log_x": st.session_state.get("s_log_x", False), #tab1
        "z_bin": st.session_state.get("z_bin", 5), #tab2
        "z_min": st.session_state.get("z_min", -100), #tab2
        "z_max": st.session_state.get("z_max", 100), #tab2
        "z_dotsize": st.session_state.get("z_dotsize", 50), #tab2
        "c_figwidth": st.session_state.get("c_figwidth", 6.0), #tab3
        "c_barwidth": st.session_state.get("c_barwidth", 0.8), #tab3
        "gmm_binwidth": st.session_state.get("gmm_binwidth", 10), #tab4
        "gmm_maxpops": st.session_state.get("gmm_maxpops", 4), #tab4
        "gmm_xmax": st.session_state.get("gmm_xmax", 500), #tab4
        "tab5_color_override": st.session_state.get("tab5_color_override", False), #tab5
        "tab6_color_override": st.session_state.get("tab6_color_override", False), #tab6
        "t6_bin": st.session_state.get("t6_bin", 25), #tab6
        "s_show_sd": st.session_state.get("s_show_sd", True), #tab1
        "z_show_sd": st.session_state.get("z_show_sd", True), #tab2
        "c_show_sd": st.session_state.get("c_show_sd", True), #tab3
    }
    
        # --- FIXED: LOAD SETTINGS ---
    st.header("3. Save & Load Settings")
    uploaded_settings = st.file_uploader("Upload a saved settings file (.json)", type=["json"])
    if uploaded_settings is not None:
        # Prevent infinite reload loops by checking if we just loaded this file
        if st.session_state.get("last_loaded_file") != uploaded_settings.name:
            try:
                saved_prefs = json.load(uploaded_settings)
                for k, v in saved_prefs.items():
                    st.session_state[k] = v
                
                # Remember that we loaded this file and force a UI refresh
                st.session_state["last_loaded_file"] = uploaded_settings.name
                st.rerun() 
            except Exception:
                st.error("Invalid settings file.")
                
    st.download_button(
        label="📥 Download Current Settings",
        data=json.dumps(current_settings, indent=4),
        file_name="ZetaSphere_Graph_Settings.json",
        mime="application/json",
        use_container_width=True
    )

    # --- NEW: Help Guide Link Button ---
    st.markdown("---")
    st.subheader("📖 Documentation")
    st.link_button(
        label="View Help Guide (PDF)", 
        url="https://github.com/Dagoshi85R/Nanoparticle-Histogram-Analyzer/blob/main/Histogram_Analyzer_1.532.pdf",
        use_container_width=True
    )

    # --- Reference ---
    st.markdown("---")
    with st.popover("📚 Cite this Software", use_container_width=True):
        st.markdown("**If you use this software, please cite it as below:**")
        
        st.markdown(
            "Gonzalez-Silvera, D. (2026). *Nanoparticle Histogram Analyzer* (Version 1.0.0) [Computer software]. "
            "[GitHub](https://github.com/Dagoshi85R/nanoparticle-histogram-analyzer) | "
            "[ORCID](https://orcid.org/0000-0002-0278-5724)"
        )
        
        tab_bib, tab_cff = st.tabs(["BibTeX", "CFF"])
        with tab_bib:
            st.code(
"""@software{Gonzalez-Silvera_Nanoparticle_Histogram_Analyzer_2026,
  author  = {Gonzalez-Silvera, Daniel},
  title   = {{Nanoparticle Histogram Analyzer}},
  version = {1.0.0},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/Dagoshi85R/nanoparticle-histogram-analyzer}
}""",
                language="bibtex"
            )
        with tab_cff:
            st.code(
"""cff-version: 1.2.0
message: "If you use this software, please cite it as below."
authors:
  - family-names: "Gonzalez-Silvera"
    given-names: "Daniel"
    orcid: "https://orcid.org/0000-0002-0278-5724"
title: "Nanoparticle Histogram Analyzer"
version: 1.0.0
date-released: 2026-12-15
url: "https://github.com/Dagoshi85R/nanoparticle-histogram-analyzer" """,
                language="yaml"
            )


# --- Helper Functions ---

def parse_zetasphere_folder_name(path_string):
    """Extracts the clean sample name and dilution factor from ZetaSphere folder paths inside a Master Zip."""
    parts = path_string.replace('\\', '/').split('/')
    if len(parts) > 1:
        folder_name = parts[-2] 
        clean_name = folder_name.lstrip('.')
        # Regex now captures BOTH the name (group 1) and the dilution number (group 2)
        match = re.search(r'^\d{5}_\d{8}_(.*)_df([\d\.]+)$', clean_name)
        if match:
            sample_name = match.group(1)
            dilution_factor = float(match.group(2))
            return sample_name, dilution_factor
    return None, 1.0

def parse_file_info(filename):
    # Allows it to accept either a Streamlit UploadedFile object or a raw string path
    if hasattr(filename, 'name'):
        filename = filename.name
        
    # Extract just the base filename in case a full path is passed
    base_name = filename.replace('\\', '/').split('/')[-1]
    parts = base_name.split('_')
    
    measurement = "Unknown"
    channel_str = ""
    
    # Extract measurement and channel string strictly by their position in the filename structure
    if len(parts) >= 4:
        meas_part = parts[2].lower()
        if meas_part == "size":
            measurement = "Size"
            channel_str = parts[3].lower()
        elif meas_part == "concentration":
            measurement = "Concentration"
            channel_str = parts[3].lower()
        elif meas_part == "colocalization":
            measurement = "Colocalization"
            channel_str = parts[3].lower()
        elif meas_part == "zeta":
            if parts[3].lower() == "potential" and len(parts) >= 5:
                measurement = "Zeta_Potential"
                channel_str = parts[4].lower()
            else:
                measurement = "Zeta_Potential"
                channel_str = parts[3].lower()
                
    # Extract clean channel names
    channel_name = "Unknown"
    if measurement == "Colocalization":
        found = []
        for code, (c_name, color) in DEFAULT_CHANNELS.items():
            idx = channel_str.find(code.lower())
            if idx != -1:
                found.append((idx, c_name, color))
        found.sort()
        if len(found) >= 2:
            channel_name = f"{found[0][1]} vs {found[1][1]}"
        else:
            channel_name = "Colocalization"
    else:
        for code, (c_name, color) in DEFAULT_CHANNELS.items():
            if code.lower() in channel_str:
                channel_name = c_name
                break
                
    return measurement, channel_name

@st.cache_data
def extract_dataframe(file_name, _uploaded_zip):
    try:
        with zipfile.ZipFile(_uploaded_zip) as z:
            csv_files = [f for f in z.namelist() if f.endswith('measurement_result.csv')]
            if not csv_files: csv_files = [f for f in z.namelist() if f.endswith('.csv')]
            if csv_files:
                with z.open(csv_files[0]) as f: return pd.read_csv(f)
    except Exception:
        pass 
    return None

# --- NEW: Extract exact machine concentration ---
@st.cache_data
def extract_true_concentration(file_name, _uploaded_zip):
    try:
        with zipfile.ZipFile(_uploaded_zip) as z:
            info_files = [f for f in z.namelist() if f.endswith('recording_info.csv')]
            if info_files:
                with z.open(info_files[0]) as f:
                    info_df = pd.read_csv(f)
                    if 'concentration' in info_df.columns:
                        return float(info_df['concentration'].iloc[0])
    except Exception:
        pass 
    return None

def find_data_column(df, possible_names):
    for col in df.columns:
        if any(name.lower() == col.lower() for name in possible_names): return col
    for col in df.columns:
        if any(name.lower() in col.lower() for name in possible_names): return col
    return None

def get_mode_from_kde(series):
    data = series.dropna()
    if len(data) < 2: return np.nan
    kde = gaussian_kde(data)
    x_vals = np.linspace(data.min(), data.max(), 1000)
    return x_vals[np.argmax(kde(x_vals))]

def get_span(series):
    clean_data = pd.to_numeric(series, errors='coerce').dropna()
    if len(clean_data) < 2: return np.nan
    d10, d50, d90 = np.percentile(clean_data, [10, 50, 90])
    return (d90 - d10) / d50 if d50 > 0 else np.nan

def get_fwhm_from_kde(series):
    clean_data = pd.to_numeric(series, errors='coerce').dropna()
    if len(clean_data) < 2 or clean_data.std() == 0: return np.nan
    kde = gaussian_kde(clean_data)
    x_vals = np.linspace(clean_data.min(), clean_data.max(), 1000)
    y_vals = kde(x_vals)
    max_idx = np.argmax(y_vals)
    half_max = np.max(y_vals) / 2.0
    
    left_half = x_vals[:max_idx][np.argmin(np.abs(y_vals[:max_idx] - half_max))] if max_idx > 0 else x_vals[0]
    right_half = x_vals[max_idx:][np.argmin(np.abs(y_vals[max_idx:] - half_max))] if max_idx < len(x_vals)-1 else x_vals[-1]
    return right_half - left_half

def get_mad(series):
    clean_data = pd.to_numeric(series, errors='coerce').dropna()
    if len(clean_data) < 2: return np.nan
    med = np.median(clean_data)
    return np.median(np.abs(clean_data - med))

def run_stats_comparisons(data_a, data_b):
    results = {}
    clean_a = pd.to_numeric(data_a, errors='coerce').dropna()
    clean_b = pd.to_numeric(data_b, errors='coerce').dropna()
    
    if len(clean_a) < 2 or len(clean_b) < 2: return results
    
    # 1. Mann-Whitney U
    _, p_val = mannwhitneyu(clean_a, clean_b, alternative='two-sided')
    results["MW p-value"] = "< 0.001" if p_val < 0.001 else f"{p_val:.3f}"
    
    # 2. Earth Mover's Distance (EMD)
    results["EMD Score"] = f"{wasserstein_distance(clean_a, clean_b):.2f}"
    
    # 3. Anderson-Darling
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad_p = anderson_ksamp([clean_a, clean_b]).pvalue
            results["AD p-value"] = "< 0.001" if ad_p <= 0.001 else ("> 0.250" if ad_p >= 0.25 else f"{ad_p:.3f}")
    except Exception:
        results["AD p-value"] = "Error"
        
    return results

def apply_custom_style(ax, title, xlabel, ylabel, xlim, bg, fg, grid, draw_legend=True):
    ax.set_facecolor(bg)
    ax.set_title(title, color=fg, fontsize=title_size)
    ax.set_xlabel(xlabel, color=fg, fontsize=label_size)
    ax.set_ylabel(ylabel, color=fg, fontsize=label_size)
    if xlim is not None: ax.set_xlim(xlim)
    
    # --- FIXED: Removes the empty white space below the zero line on "only smoothbar" ---
    ax.set_ylim(bottom=0)

    # Apply tick size and axis box thickness
    ax.tick_params(colors=fg, labelsize=label_size, width=axes_width)
    for spine in ax.spines.values(): 
        spine.set_color(fg)
        spine.set_linewidth(axes_width)
        
    if grid: ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.3, color=fg)
    
    # Apply legend formatting
    if draw_legend:
        # Check if there is data to label to avoid the empty square bug
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            # Save the title if Seaborn already created one
            existing_leg = ax.get_legend()
            leg_title = existing_leg.get_title().get_text() if existing_leg and existing_leg.get_title() else None
            
            # Rebuild the legend in the user's chosen location
            leg = ax.legend(loc=legend_position, fontsize=legend_size)
            
            if leg is not None:
                if leg_title: 
                    leg.set_title(leg_title)
                for text in leg.get_texts(): 
                    text.set_color(fg)
                    text.set_fontsize(legend_size)
                if leg.get_title(): 
                    leg.get_title().set_color(fg)
                    leg.get_title().set_fontsize(legend_size)
                leg.get_frame().set_facecolor(bg)
                leg.get_frame().set_edgecolor(fg)
                leg.get_frame().set_linewidth(axes_width)
    else:
        # If "Show Legend" is unchecked, actively delete any existing legends
        if ax.get_legend() is not None:
            ax.get_legend().remove()

def plot_custom_distribution(ax, data, feature_col, bins, x_vals, bin_width, color, style, line_width, label, display_style, show_sd_band=False):
    # Force data to be strictly numeric and perfectly align it
    df_clean = data.copy()
    df_clean[feature_col] = pd.to_numeric(df_clean[feature_col], errors='coerce')
    df_clean = df_clean.dropna(subset=[feature_col])
    
    x_data = df_clean[feature_col].values
    
    # FAILSAFE: Skip drawing curves for files with 0 or 1 particle
    if len(x_data) < 2: return
    
    # Extract and securely format the weights
    w = None
    if 'Weight' in df_clean.columns:
        df_clean['Weight'] = pd.to_numeric(df_clean['Weight'], errors='coerce').fillna(1.0)
        w = df_clean['Weight'].values
        
    counts, edges = np.histogram(x_data, bins=bins, weights=w)
    
    hist_lbl = label if display_style == "Histogram Only" else None
    curve_lbl = label if display_style in ["Smooth Curve Only", "Both (Bar + Curve)"] else None
    
    # Draw Bars 
    if display_style in ["Histogram Only", "Both (Bar + Curve)"]:
        ax.hist(x_data, bins=bins, weights=w, histtype='step', color=color, linewidth=line_width, linestyle=style, label=hist_lbl)
        ax.hist(x_data, bins=bins, weights=w, histtype='stepfilled', color=color, alpha=0.2, linewidth=0)
        
    # Draw Lines
    if display_style in ["Smooth Curve Only", "Both (Bar + Curve)"]:
        can_draw_sd = (
            show_sd_band
            and display_style == "Smooth Curve Only"
            and 'Replicate_ID' in df_clean.columns
            and 'N_Replicates' in df_clean.columns
            and int(df_clean['N_Replicates'].iloc[0]) > 1
        )
        
        if can_draw_sd:
            n_reps = int(df_clean['N_Replicates'].iloc[0])
            
            if globals().get('use_kde', False) and np.std(x_data) > 0:
                rep_curves = []
                for r in range(n_reps):
                    rep_x = df_clean.loc[df_clean['Replicate_ID'] == r, feature_col].values
                    if len(rep_x) >= 2 and np.std(rep_x) > 0:
                        rep_curves.append(gaussian_kde(rep_x)(x_vals) * len(rep_x) * bin_width)
                    else:
                        rep_curves.append(np.zeros_like(x_vals))
                y_mean = np.mean(rep_curves, axis=0)
                y_sd = np.std(rep_curves, axis=0, ddof=1)
                
                ax.plot(x_vals, y_mean, color=color, linestyle=style, linewidth=line_width, label=curve_lbl)
                ax.fill_between(x_vals, np.maximum(0, y_mean - y_sd), y_mean + y_sd, color=color, alpha=0.25, linewidth=0)
            else:
                rep_counts = []
                for r in range(n_reps):
                    rep_x = df_clean.loc[df_clean['Replicate_ID'] == r, feature_col].values
                    c_r, _ = np.histogram(rep_x, bins=bins)
                    rep_counts.append(c_r)
                mean_counts = np.mean(rep_counts, axis=0)
                sd_counts = np.std(rep_counts, axis=0, ddof=1)
                
                centers = edges[:-1] + (bin_width / 2)
                centers_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                counts_line = np.concatenate(([0], mean_counts, [0]))
                sd_line = np.concatenate(([0], sd_counts, [0]))
                
                ax.plot(centers_line, counts_line, color=color, linestyle=style, linewidth=line_width, label=curve_lbl)
                ax.fill_between(centers_line, np.maximum(0, counts_line - sd_line), counts_line + sd_line, color=color, alpha=0.25, linewidth=0)
        else:
            # Standard curve drawing (no SD band)
            if globals().get('use_kde', False) and np.std(x_data) > 0:
                kde = gaussian_kde(x_data, weights=w)
                total_weight = w.sum() if w is not None else len(x_data)
                y_smooth = kde(x_vals) * total_weight * bin_width
                ax.plot(x_vals, y_smooth, color=color, linestyle=style, linewidth=line_width, label=curve_lbl)
                if display_style == "Smooth Curve Only":
                    ax.fill_between(x_vals, 0, y_smooth, color=color, alpha=0.1)
            else:
                centers = edges[:-1] + (bin_width / 2)
                centers_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                counts_line = np.concatenate(([0], counts, [0]))
                
                ax.plot(centers_line, counts_line, color=color, linestyle=style, linewidth=line_width, label=curve_lbl)
                if display_style == "Smooth Curve Only":
                    ax.fill_between(centers_line, 0, counts_line, color=color, alpha=0.1)

def plot_central_marker(ax, data, color, marker_type):
    val = np.nan
    if marker_type == "Median": val = data.median()
    elif marker_type == "Mode": val = calculate_stable_mode(data) # <-- Now uses the stable ZetaSphere math!
    elif marker_type == "Mean": val = data.mean()
    
    if pd.notna(val):
        ax.axvline(val, color=color, linestyle=':', linewidth=1.5, alpha=0.8)

def create_download_buttons(fig, filename_prefix):
    dl_col1, dl_col2 = st.columns(2)
    
    # Generate PNG
    buf_png = io.BytesIO()
    fig.savefig(buf_png, format="png", bbox_inches="tight", dpi=300, transparent=True)
    buf_png.seek(0)
    with dl_col1:
        st.download_button(
            label="📥 PNG",
            data=buf_png,
            file_name=f"{filename_prefix}.png",
            mime="image/png",
            use_container_width=True
        )
        
    # Generate SVG
    buf_svg = io.BytesIO()
    fig.savefig(buf_svg, format="svg", bbox_inches="tight", transparent=True)
    buf_svg.seek(0)
    with dl_col2:
        st.download_button(
            label="📥 SVG",
            data=buf_svg,
            file_name=f"{filename_prefix}.svg",
            mime="image/svg+xml",
            use_container_width=True
        )

# --- Main App Layout & Data Processing ---
if not uploaded_files:
    st.info("Please upload your ZetaSphere .zip files in the sidebar to begin analysis.")
else:
    processed_data = {'Size': {}, 'Zeta_Potential': {}, 'Concentration': {}, 'Colocalization': {}}
    
    # --- Master Zip Unpacking & Folder Name Detection ---
    files_to_process = []
    for file in sorted(uploaded_files, key=lambda x: x.name):
        file.seek(0)
        try:
            with zipfile.ZipFile(file) as z:
                nested_zips = sorted([f for f in z.namelist() if f.endswith('.zip')])
                
                if nested_zips:
                    for nested in nested_zips:
                        # Grab BOTH the name and the dilution
                        custom_name, custom_dilution = parse_zetasphere_folder_name(nested)
                        
                        inner_zip_bytes = z.read(nested)
                        inner_file_obj = io.BytesIO(inner_zip_bytes)
                        inner_file_obj.name = nested.split('/')[-1] 
                        
                        files_to_process.append({
                            'file_obj': inner_file_obj,
                            'filename': inner_file_obj.name,
                            'custom_name': custom_name,
                            'custom_dilution': custom_dilution # <-- Added!
                        })
                else:
                    files_to_process.append({
                        'file_obj': file,
                        'filename': file.name,
                        'custom_name': None,
                        'custom_dilution': 1.0 # Default if standard zip
                    })
        except Exception:
            pass

    # --- NEW: REPLICATE DETECTOR & DYNAMIC UI ---
    replicate_map = {}
    for item in files_to_process:
        item['file_obj'].seek(0)
        measurement, channel = parse_file_info(item['file_obj'])
        # Identify by the Master Zip folder name, or fallback to the file name
        identifier = item['custom_name'] if item['custom_name'] else item['filename']
        
        group_key = (measurement, channel, identifier)
        if group_key not in replicate_map:
            replicate_map[group_key] = []
        replicate_map[group_key].append(item)

    # Check if any group has more than 1 file
    has_replicates = any(len(group) > 1 for group in replicate_map.values())

    replicate_strategy = "Treat as Separate"
    if has_replicates:
        st.info("🔄 **Technical Replicates Detected!** Multiple files share the exact same sample name.")
        replicate_strategy = st.radio(
            "How would you like to handle these replicates?", 
            ["Treat as Separate (Auto-number)", "Sum (Pool) Data", "Average Data (Preserve Scale)"],
            key="rep_strategy"
        )
        st.markdown("---")

    # --- Standard Processing Loop (Upgraded for Replicates) ---
    for group_key, items_list in replicate_map.items():
        measurement, channel, identifier = group_key
        
        # Grab the standard color for this channel
        default_color = '#000000'
        for raw_code, (name, hex_code) in DEFAULT_CHANNELS.items():
            if name == channel: default_color = hex_code
            
        if channel not in processed_data.get(measurement, {}): 
            processed_data[measurement][channel] = []
            
        # --- PATH A: No Replicates OR User Chose "Separate" ---
        if len(items_list) == 1 or replicate_strategy == "Treat as Separate (Auto-number)":
            for idx, item in enumerate(items_list):
                f_obj = item['file_obj']
                f_obj.seek(0)
                df = extract_dataframe(item['filename'], f_obj)
                f_obj.seek(0)
                true_conc = extract_true_concentration(item['filename'], f_obj)
                
                if df is not None:
                    if item['custom_name']:
                        base_name = item['custom_name']
                        label = f"{channel} - {base_name} (Rep {idx+1})" if len(items_list) > 1 else f"{channel} - {base_name}"
                    else:
                        base_name = f"Sample {len(processed_data[measurement][channel]) + 1}"
                        label = f"{channel} ({base_name} - Rep {idx+1})" if len(items_list) > 1 else f"{channel} ({base_name})"
                        
                    processed_data[measurement][channel].append({
                        'filename': item['filename'], 
                        'df': df, 
                        'label': label,
                        'color': default_color, 
                        'active': True, 
                        'dilution': item.get('custom_dilution', 1.0),
                        'true_concentration': true_conc
                    })
                    
        # --- PATH B: User Chose "Sum" or "Average" ---
        else:
            dfs, true_concs, replicate_stats = [], [], []
            
            for rep_idx, item in enumerate(items_list):
                f_obj = item['file_obj']
                f_obj.seek(0)
                df = extract_dataframe(item['filename'], f_obj)
                f_obj.seek(0)
                tc = extract_true_concentration(item['filename'], f_obj)
                
                if df is not None:
                    df = df.copy()
                    df['Replicate_ID'] = rep_idx
                    dfs.append(df)
                    replicate_stats.append({'count': len(df), 'true_concentration': tc})
                if tc is not None: true_concs.append(tc)
                
            if dfs:
                pooled_df = pd.concat(dfs, ignore_index=True)
                
                # --- Apply exact Weights and strict Label Suffixes ---
                if replicate_strategy == "Average Data (Preserve Scale)":
                    pooled_df['Weight'] = 1.0 / len(dfs)
                    pooled_df['N_Replicates'] = len(dfs)
                    suffix = "(Averaged)"
                    final_tc = sum(true_concs) / len(true_concs) if true_concs else None
                else:
                    pooled_df['Weight'] = 1.0
                    suffix = "(Pooled)"
                    final_tc = sum(true_concs) if true_concs else None
                
                if items_list[0]['custom_name']:
                    label = f"{channel} - {items_list[0]['custom_name']} {suffix}"
                else:
                    label = f"{channel} (Sample {len(processed_data[measurement][channel]) + 1} - {suffix})"
                
                processed_data[measurement][channel].append({
                    'filename': items_list[0]['filename'], 
                    'df': pooled_df, 
                    'label': label,
                    'color': default_color, 
                    'active': True, 
                    'dilution': items_list[0].get('custom_dilution', 1.0),
                    'true_concentration': final_tc,
                    'replicate_stats': replicate_stats
                })

    with st.expander("🎨 Customize Individual Samples (Labels & Colors)", expanded=True):
        st.markdown("Toggle specific files on/off, rename them, and assign unique colors.")
        cols = st.columns(3)
        col_idx = 0
        for meas, channels in processed_data.items():
            for ch, items in channels.items():
                for idx, item in enumerate(items):
                    with cols[col_idx % 3]:
                        # By adding the strategy to the key, Streamlit forgets the old cached labels when you switch modes!
                        strat_tag = replicate_strategy.split()[0]
                        safe_name = item['filename'].replace('.', '_').replace(' ', '_') + f"_{meas}_{idx}_{strat_tag}"
                        st.markdown(f"**{meas}: {ch} (File {idx+1})**")
                        item['active'] = st.checkbox("Show Sample", value=item['active'], key=f"act_{safe_name}")
                        item['label'] = st.text_input("Label", value=item['label'], key=f"lbl_{safe_name}")
                        item['color'] = st.color_picker("Color", value=item['color'], key=f"col_{safe_name}")
                        st.write("---")
                    col_idx += 1

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Multi-Sample Size", "Zeta Potential", "Concentration", "Population Analysis (GMM)", "Colocalization", "Colocalization Quality"])


    # ==========================================
    # TAB 1: SIZE OVERVIEW & MULTI-SAMPLE
    # ==========================================
    with tab1:
        st.header("Size Distribution & Channel Selection")
        if not processed_data['Size']:
            st.warning("No 'Size' measurement files detected.")
        else:
            available_channels = list(processed_data['Size'].keys())
            active_channels = st.multiselect("Toggle Channels On/Off:", available_channels, default=available_channels)
            
            col1, col2 = st.columns([1, 3])
            with col1:
                size_bin_width = st.slider("Size Bin Width (nm)", 1, 50, 10, key="s_bin")
                max_x_size = st.number_input("Max X-Axis Limit (nm)", 100, 2000, 1000, key="s_max")
                log_x = st.checkbox("Logarithmic Scale", value=False, key="s_log_x", help="Applies a base-10 logarithmic scale to the size axis.")
                show_sd_size = False
                if replicate_strategy == "Average Data (Preserve Scale)":
                    show_sd_size = st.checkbox(
                        "Show ±SD Error Band",
                        value=True,
                        disabled=(display_style != "Smooth Curve Only"),
                        key="s_show_sd",
                        help="Shades ±1 SD across technical replicates (active when Plot Style is set to 'Smooth Curve Only')."
                    )


                st.markdown("---")
                enable_roi = st.checkbox("🔬 Enable ROI Gating", help="Calculate number of particles for a specific size range.")
                if enable_roi:
                    roi_col1, roi_col2 = st.columns(2)
                    with roi_col1:
                        roi_min = st.number_input("ROI Min (nm)", min_value=0, max_value=int(max_x_size), value=30, step=1)
                    with roi_col2:
                        roi_max = st.number_input("ROI Max (nm)", min_value=0, max_value=int(max_x_size), value=150, step=1)
                    
                    if roi_min > roi_max:
                        roi_min, roi_max = roi_max, roi_min
                st.markdown("---")
            
            with col2:
                bins = np.arange(0, max_x_size + size_bin_width, size_bin_width)
                x_vals = np.linspace(0, max_x_size, 500)
                line_styles = ['-', '--', ':', '-.']
                
                current_limit = (10, max_x_size) if log_x else (0, max_x_size)
                
                entities = []
                for ch in active_channels:
                    active_items = [i for i in processed_data['Size'][ch] if i['active']]
                    if not active_items: continue
                    
                    for idx, item in enumerate(active_items):
                        f_col = find_data_column(item['df'], ['particle size', 'size', 'diameter'])
                        style = '-' if force_solid else line_styles[idx % len(line_styles)]
                        if f_col:
                            # Pass the full DataFrame down so the graphing functions can access the Weight column
                            entities.append({"label": item['label'], "data": item['df'][f_col].dropna(), "full_df": item['df'], "f_col": f_col, "color": item['color'], "style": style})

                if entities and palette_choice != "Custom (Sample Colors)":
                    palette_name = PALETTES[palette_choice]
                    discrete_palettes = ['colorblind', 'Set1', 'Set2', 'Set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'Paired', 'Accent', 'Dark2', 'tab10', 'tab20']
                    
                    if palette_name in discrete_palettes:
                        hex_colors = sns.color_palette(palette_name, n_colors=max(1, len(entities))).as_hex()
                    else:
                        full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                        if len(entities) == 1:
                            hex_colors = [full_pal[128]] 
                        else:
                            indices = np.linspace(0, 255, len(entities)).astype(int)
                            hex_colors = [full_pal[idx] for idx in indices]
                            
                    for i, ent in enumerate(entities): 
                        ent["color"] = hex_colors[i]

                if not entities:
                    st.info("No active data to plot.")
                else:
                    if multi_layout == "Overlay (Default)":
                        fig, ax = plt.subplots(figsize=(10, 5))
                        fig.patch.set_facecolor(bg_color)
                        
                        if log_x: ax.set_xscale('log')
                        
                        for ent in entities:
                            plot_custom_distribution(ax, ent['full_df'], ent['f_col'], bins, x_vals, size_bin_width, ent['color'], ent['style'], line_width, ent['label'], display_style, show_sd_band=show_sd_size)
                            if central_marker != "None": plot_central_marker(ax, ent['data'], ent['color'], central_marker)
                        
                        if enable_roi:
                            ax.axvspan(roi_min, roi_max, color='gray', alpha=0.15, zorder=0)
                            ax.axvline(roi_min, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                            ax.axvline(roi_max, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                            
                        apply_custom_style(ax, "Size Distribution", "Hydrodynamic Diameter (nm)", "Count", current_limit, bg_color, axes_color, show_grid, draw_legend=show_legend)
                        st.pyplot(fig)
                        create_download_buttons(fig, "Size_Distribution")

                    elif multi_layout == "Facet Grid":
                        cols = 2
                        rows = math.ceil(len(entities) / cols)
                        if rows == 0: rows = 1
                        fig, axes = plt.subplots(rows, cols, figsize=(10, max(4, rows * 3.5)), squeeze=False, sharey=facet_share_y)
                        fig.patch.set_facecolor(bg_color)
                        
                        global_max_y = 0
                        if facet_share_y:
                            for ent in entities:
                                clean_data = ent['data']
                                w = ent['full_df']['Weight'] if 'Weight' in ent['full_df'].columns else None
                                
                                if len(clean_data) > 1:
                                    counts, _ = np.histogram(clean_data, bins=bins, weights=w)
                                    bar_max = max(counts)
                                    
                                    curve_max = 0
                                    if use_kde:
                                        total_w = w.sum() if w is not None else len(clean_data)
                                        curve_max = max(gaussian_kde(clean_data, weights=w)(x_vals) * total_w * size_bin_width)
                                        
                                    global_max_y = max(global_max_y, bar_max, curve_max)
                        
                        for i, ent in enumerate(entities):
                            ax = axes[i // cols, i % cols]
                            if log_x: ax.set_xscale('log')
                                
                            plot_custom_distribution(ax, ent['full_df'], ent['f_col'], bins, x_vals, size_bin_width, ent['color'], ent['style'], line_width, ent['label'], display_style, show_sd_band=show_sd_size)
                            if central_marker != "None": plot_central_marker(ax, ent['data'], ent['color'], central_marker)
                            
                            if enable_roi:
                                ax.axvspan(roi_min, roi_max, color='gray', alpha=0.15, zorder=0)
                                ax.axvline(roi_min, color='gray', linestyle='--', alpha=0.7)
                                ax.axvline(roi_max, color='gray', linestyle='--', alpha=0.7)
                                
                            apply_custom_style(ax, ent['label'], "Hydrodynamic Diameter (nm)", "Count", current_limit, bg_color, axes_color, show_grid, draw_legend=False)
                            
                            if facet_share_y and global_max_y > 0:
                                pad = 1.25 if (show_sd_size and display_style == "Smooth Curve Only") else 1.05
                                ax.set_ylim(0, global_max_y * pad)
                        
                        for j in range(len(entities), rows * cols): fig.delaxes(axes.flatten()[j])
                        plt.tight_layout()
                        st.pyplot(fig)
                        create_download_buttons(fig, "Size_Distribution")

                    elif multi_layout == "Ridgeline (Joyplot)":
                        fig, ax = plt.subplots(figsize=(10, max(5, len(entities) * 0.85)))
                        fig.patch.set_facecolor(bg_color)
                        ax.set_facecolor(bg_color)
                        
                        if log_x: ax.set_xscale('log')
                        
                        max_h = 0
                        poly_data = []
                        for ent in entities:
                            clean_data = ent['data']
                            w = ent['full_df']['Weight'] if 'Weight' in ent['full_df'].columns else None
                            
                            if len(clean_data) > 1:
                                if use_kde:
                                    total_w = w.sum() if w is not None else len(clean_data)
                                    y_line = gaussian_kde(clean_data, weights=w)(x_vals) * total_w * size_bin_width
                                    x_line = x_vals
                                else:
                                    counts, edges = np.histogram(clean_data, bins=bins, weights=w)
                                    centers = edges[:-1] + (size_bin_width / 2)
                                    x_line = np.concatenate(([0], centers, [edges[-1] + (size_bin_width / 2)]))
                                    y_line = np.concatenate(([0], counts, [0]))
                                
                                max_h = max(max_h, max(y_line))
                                poly_data.append((x_line, y_line, ent))
                            else:
                                poly_data.append((None, None, ent))
                                
                        offset_step = max_h * 0.4 if max_h > 0 else 1 
                        y_ticks, y_labels = [], []
                        
                        for i, (x_line, y_line, ent) in enumerate(reversed(poly_data)):
                            current_offset = i * offset_step
                            if y_line is not None:
                                ax.fill_between(x_line, current_offset, y_line + current_offset, color=ent['color'], alpha=0.6)
                                ax.plot(x_line, y_line + current_offset, color=ent['color'], lw=line_width)
                                if central_marker != "None":
                                    plot_central_marker(ax, ent['data'], ent['color'], central_marker)
                                        
                            ax.axhline(current_offset, color=axes_color, lw=0.5, alpha=0.4)
                            y_ticks.append(current_offset)
                            y_labels.append(ent['label'])
                            
                        if enable_roi:
                            ax.axvspan(roi_min, roi_max, color='gray', alpha=0.15, zorder=0)
                            ax.axvline(roi_min, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                            ax.axvline(roi_max, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                            
                        ax.set_yticks(y_ticks)
                        ax.set_yticklabels(y_labels, color=axes_color)
                        apply_custom_style(ax, "Ridgeline Size Comparison", "Hydrodynamic Diameter (nm)", "", current_limit, bg_color, axes_color, show_grid, draw_legend=False)
                        st.pyplot(fig)
                        create_download_buttons(fig, "Size_Distribution")

                    elif multi_layout == "Violin Plot":
                        violin_data = []
                        palette_dict = {}
                        for ent in entities:
                            tmp_df = pd.DataFrame({'Size': ent['data'], 'Sample': ent['label']})
                            violin_data.append(tmp_df)
                            palette_dict[ent['label']] = ent['color']
                            
                        df_violin = pd.concat(violin_data, ignore_index=True)
                        fig, ax = plt.subplots(figsize=(10, 6))
                        fig.patch.set_facecolor(bg_color)
                        
                        if log_x: ax.set_yscale('log')
                        
                        inner_style = "quart" if central_marker in ["Median", "Mean", "Mode"] else None
                        
                        sns.violinplot(
                            data=df_violin, x='Sample', y='Size', hue='Sample',
                            palette=palette_dict, inner=inner_style, linewidth=line_width, ax=ax
                        )
                        
                        if enable_roi:
                            ax.axhspan(roi_min, roi_max, color='gray', alpha=0.15, zorder=0)
                            ax.axhline(roi_min, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                            ax.axhline(roi_max, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
                        
                        ax.set_xlabel("")
                        ax.tick_params(colors=axes_color, labelsize=label_size)
                        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
                        
                        apply_custom_style(ax, "Violin Plot Size Comparison", "", "Hydrodynamic Diameter (nm)", None, bg_color, axes_color, show_grid, draw_legend=show_legend)
                        ax.set_ylim(current_limit)
                        apply_custom_style(ax, "Violin Plot Size Comparison", "", "Hydrodynamic Diameter (nm)", None, bg_color, axes_color, show_grid, draw_legend=False)
                        
                        if show_legend:
                            import matplotlib.patches as mpatches
                            leg_size = legend_size if 'legend_size' in locals() else label_size
                            legend_patches = [mpatches.Patch(facecolor=ent['color'], edgecolor=axes_color, label=ent['label']) for ent in entities]
                            leg = ax.legend(handles=legend_patches, loc=legend_position, facecolor=bg_color, edgecolor=axes_color, labelcolor=axes_color, fontsize=leg_size)
                            leg.get_frame().set_linewidth(axes_width)
                        
                        st.pyplot(fig)
                        create_download_buttons(fig, "Size_Distribution_Violin")

            if enable_roi and entities:
                st.markdown("---")
                st.subheader(f"🎯 Region of Interest (ROI) particles: {roi_min} nm - {roi_max} nm")
                roi_list = []
                for ent in entities:
                    d = ent["data"]
                    total_c = len(d)
                    roi_d = d[(d >= roi_min) & (d <= roi_max)]
                    roi_c = len(roi_d)
                    roi_pct = (roi_c / total_c * 100) if total_c > 0 else 0
                    
                    roi_list.append({
                        "Sample": ent["label"],
                        "Total Particles": total_c,
                        "ROI Count": roi_c,
                        "ROI Percentage (%)": round(roi_pct, 2)
                    })
                st.dataframe(pd.DataFrame(roi_list), use_container_width=True)
                st.caption("💡 **Note on Concentration:** Concentration of particles is analyzed specifically in the Concentration module.")

            st.markdown("---")
            st.subheader("📊 Statistical Comparison (Size)")
            if entities:
                summary_list = []
                for ent in entities:
                    d = ent["data"]
                    summary_list.append({
                        "Sample": ent["label"], 
                        "Count": len(d), 
                        "Mean (nm)": round(d.mean(), 1), 
                        "Median (nm)": round(d.median(), 1), 
                        "Mode (nm)": calculate_stable_mode(d), 
                        "SD (nm)": round(d.std(), 1), 
                        "MAD (nm)": round(get_mad(d), 1), 
                        "Span": round(get_span(d), 3), 
                        "FWHM (nm)": round(get_fwhm_from_kde(d), 1)
                    })
                st.dataframe(pd.DataFrame(summary_list), use_container_width=True)
                
                if len(entities) > 1:
                    st.info("""
                    **📚 Understanding the Statistical Tests:**
                    * **Mann-Whitney U:** Gives a p-value for the shift in the median.
                    * **Anderson-Darling:** Gives a p-value testing if the overall shape and tails of the distributions are different.
                    * **Earth Mover's Distance (EMD):** This does not yield a p-value. Instead, it gives a physical "Distance Score" (in nm or mV). A score of 0.0 means the histograms are identical. The higher the number, the more physical "work" is required to make one curve look like the other.
                    """)
                    st.markdown("*All-vs-All Pairwise Comparisons*")
                    pairwise_list = []
                    for ent_a, ent_b in itertools.combinations(entities, 2):
                        row_data = {"Sample A": ent_a["label"], "Sample B": ent_b["label"]}
                        row_data.update(run_stats_comparisons(ent_a["data"], ent_b["data"]))
                        pairwise_list.append(row_data)
                    st.dataframe(pd.DataFrame(pairwise_list), use_container_width=True)

    # ==========================================
    # TAB 2: ZETA POTENTIAL
    # ==========================================
    with tab2:
        st.header("Zeta Potential Histogram")
        if not processed_data['Zeta_Potential']:
            st.warning("No 'Zeta_Potential' measurement files detected.")
        else:
            available_zeta_channels = list(processed_data['Zeta_Potential'].keys())
            active_zeta_channels = st.multiselect("Toggle Zeta Channels On/Off:", available_zeta_channels, default=available_zeta_channels)
            
            col3, col4 = st.columns([1, 3])
            with col3:
                zeta_bin_width = st.slider("Zeta Bin Width (mV)", 1, 20, 5, key="z_bin")
                min_x_zeta = st.number_input("Min X-Axis Limit (mV)", -200, 0, -100, key="z_min")
                max_x_zeta = st.number_input("Max X-Axis Limit (mV)", 0, 200, 100, key="z_max")
                show_sd_zeta = False
                if replicate_strategy == "Average Data (Preserve Scale)":
                    show_sd_zeta = st.checkbox(
                        "Show ±SD Error Band",
                        value=True,
                        disabled=(display_style != "Smooth Curve Only"),
                        key="z_show_sd",
                        help="Shades ±1 SD across technical replicates (active when Plot Style is set to 'Smooth Curve Only')."
                    )

                st.markdown("---")
                show_marginal = st.checkbox("Show Size vs. Zeta Scatter Plot (Marginal Distributions)", value=False)
                if show_marginal:
                    bubble_mode = st.checkbox("Bubble Chart (3rd Variable)", value=False)
                    if not bubble_mode:
                        scatter_dot_size = st.slider("Scatter Dot Size", min_value=5, max_value=200, value=50, step=5, key="z_dotsize")
                    else:
                        scatter_dot_size = 50 
                
            with col4:
                bins = np.arange(min_x_zeta, max_x_zeta + zeta_bin_width, zeta_bin_width)
                x_vals = np.linspace(min_x_zeta, max_x_zeta, 500)
                line_styles = ['-', '--', ':', '-.']
                
                z_entities = []
                for ch in active_zeta_channels:
                    active_items = [i for i in processed_data['Zeta_Potential'][ch] if i['active']]
                    if not active_items: continue
                    
                    for idx, item in enumerate(active_items):
                        f_col = find_data_column(item['df'], ['zeta potential'])
                        style = '-' if force_solid else line_styles[idx % len(line_styles)]
                        if f_col:
                            # Pass the full_df so the Weight column reaches the plotting functions
                            z_entities.append({"label": item['label'], "data": item['df'][f_col].dropna(), "full_df": item['df'], "f_col": f_col, "color": item['color'], "style": style})

                if z_entities and palette_choice != "Custom (Sample Colors)":
                    palette_name = PALETTES[palette_choice]
                    discrete_palettes = ['colorblind', 'Set1', 'Set2', 'Set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'Paired', 'Accent', 'Dark2', 'tab10', 'tab20']
                    
                    if palette_name in discrete_palettes:
                        hex_colors = sns.color_palette(palette_name, n_colors=max(1, len(z_entities))).as_hex()
                    else:
                        full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                        if len(z_entities) == 1:
                            hex_colors = [full_pal[128]] 
                        else:
                            indices = np.linspace(0, 255, len(z_entities)).astype(int)
                            hex_colors = [full_pal[idx] for idx in indices]
                            
                    for i, ent in enumerate(z_entities): 
                        ent["color"] = hex_colors[i]

                if not z_entities:
                    st.info("No active data to plot.")
                else:
                    if multi_layout == "Overlay (Default)":
                        fig_zeta, ax_zeta = plt.subplots(figsize=(10, 5))
                        fig_zeta.patch.set_facecolor(bg_color)
                        for ent in z_entities:
                            plot_custom_distribution(ax_zeta, ent['full_df'], ent['f_col'], bins, x_vals, zeta_bin_width, ent['color'], ent['style'], line_width, ent['label'], display_style, show_sd_band=show_sd_zeta)
                            if central_marker != "None": plot_central_marker(ax_zeta, ent['data'], ent['color'], central_marker)
                        apply_custom_style(ax_zeta, "Zeta Potential Distribution", "Zeta Potential (mV)", "Count", (min_x_zeta, max_x_zeta), bg_color, axes_color, show_grid, draw_legend=show_legend)
                        st.pyplot(fig_zeta)
                        create_download_buttons(fig_zeta, "Zeta_Potential_Histogram")

                    elif multi_layout == "Facet Grid":
                        cols = 2
                        rows = math.ceil(len(z_entities) / cols)
                        if rows == 0: rows = 1
                        fig, axes = plt.subplots(rows, cols, figsize=(10, max(4, rows * 3.5)), squeeze=False, sharey=facet_share_y)
                        fig.patch.set_facecolor(bg_color)
                        
                        global_max_y = 0
                        if facet_share_y:
                            for ent in z_entities:
                                clean_data = ent['data'].dropna()
                                w = ent['full_df']['Weight'] if 'Weight' in ent['full_df'].columns else None
                                if len(clean_data) > 1:
                                    counts, _ = np.histogram(clean_data, bins=bins, weights=w)
                                    bar_max = max(counts)
                                    
                                    curve_max = 0
                                    if globals().get('use_kde', False):
                                        total_w = w.sum() if w is not None else len(clean_data)
                                        curve_max = max(gaussian_kde(clean_data, weights=w)(x_vals) * total_w * zeta_bin_width)
                                        
                                    global_max_y = max(global_max_y, bar_max, curve_max)
                        
                        for i, ent in enumerate(z_entities):
                            ax = axes[i // cols, i % cols]
                                
                            plot_custom_distribution(ax, ent['full_df'], ent['f_col'], bins, x_vals, zeta_bin_width, ent['color'], ent['style'], line_width, ent['label'], display_style, show_sd_band=show_sd_zeta)
                            if central_marker != "None": plot_central_marker(ax, ent['data'], ent['color'], central_marker)
                            
                            apply_custom_style(ax, ent['label'], "Zeta Potential (mV)", "Count", (min_x_zeta, max_x_zeta), bg_color, axes_color, show_grid, draw_legend=False)
                            
                            if facet_share_y and global_max_y > 0:
                                pad = 1.25 if (show_sd_zeta and display_style == "Smooth Curve Only") else 1.05
                                ax.set_ylim(0, global_max_y * pad)
                        
                        for j in range(len(z_entities), rows * cols): fig.delaxes(axes.flatten()[j])
                        plt.tight_layout()
                        st.pyplot(fig)
                        create_download_buttons(fig, "Zeta_Distribution")
                        
                    elif multi_layout == "Ridgeline (Joyplot)":
                        fig_zeta, ax_zeta = plt.subplots(figsize=(10, max(5, len(z_entities) * 0.85)))
                        fig_zeta.patch.set_facecolor(bg_color)
                        ax_zeta.set_facecolor(bg_color)
                        
                        max_h = 0
                        poly_data = []
                        for ent in z_entities:
                            clean_data = ent['data'].dropna()
                            w = ent['full_df']['Weight'] if 'Weight' in ent['full_df'].columns else None
                            if len(clean_data) > 1:
                                if globals().get('use_kde', False):
                                    total_w = w.sum() if w is not None else len(clean_data)
                                    y_line = gaussian_kde(clean_data, weights=w)(x_vals) * total_w * zeta_bin_width
                                    x_line = x_vals
                                else:
                                    counts, edges = np.histogram(clean_data, bins=bins, weights=w)
                                    centers = edges[:-1] + (zeta_bin_width / 2)
                                    x_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                                    y_line = np.concatenate(([0], counts, [0]))
                                
                                max_h = max(max_h, max(y_line))
                                poly_data.append((x_line, y_line, ent))
                            else:
                                poly_data.append((None, None, ent))
                                
                        offset_step = max_h * 0.4 if max_h > 0 else 1
                        y_ticks, y_labels = [], []
                        
                        for i, (x_line, y_line, ent) in enumerate(reversed(poly_data)):
                            current_offset = i * offset_step
                            if y_line is not None:
                                ax_zeta.fill_between(x_line, current_offset, y_line + current_offset, color=ent['color'], alpha=0.6)
                                ax_zeta.plot(x_line, y_line + current_offset, color=ent['color'], lw=line_width)
                                if central_marker != "None":
                                    plot_central_marker(ax_zeta, ent['data'], ent['color'], central_marker)
                            ax_zeta.axhline(current_offset, color=axes_color, lw=0.5, alpha=0.4)
                            y_ticks.append(current_offset)
                            y_labels.append(ent['label'])
                            
                        ax_zeta.set_yticks(y_ticks)
                        ax_zeta.set_yticklabels(y_labels, color=axes_color)
                        apply_custom_style(ax_zeta, "Ridgeline Zeta Comparison", "Zeta Potential (mV)", "", (min_x_zeta, max_x_zeta), bg_color, axes_color, show_grid, draw_legend=False)
                        st.pyplot(fig_zeta)
                        create_download_buttons(fig_zeta, "Zeta_Potential_Histogram")

                # --- Marginal Scatter Plot Logic ---
                if show_marginal and z_entities:
                    st.markdown("### Size vs. Zeta Potential Scatter Plot")
                    combined_marg_df = pd.DataFrame()
                    palette_dict = {}
                    
                    for ent in z_entities:
                        temp_df = ent['full_df'].copy()
                        temp_df['Sample'] = ent['label']
                        palette_dict[ent['label']] = ent['color']
                        combined_marg_df = pd.concat([combined_marg_df, temp_df], ignore_index=True)
                        
                    s_col = find_data_column(combined_marg_df, ['particle size', 'size', 'diameter'])
                    z_col = find_data_column(combined_marg_df, ['zeta potential'])
                    
                    if s_col and z_col:
                        jg = sns.JointGrid(data=combined_marg_df, x=s_col, y=z_col, hue='Sample', palette=palette_dict)
                        
                        if bubble_mode:
                            numeric_cols = combined_marg_df.select_dtypes(include=[np.number]).columns.tolist()
                            valid_bubble_cols = [c for c in numeric_cols if c.lower() not in [s_col.lower(), z_col.lower(), 'channel']]
                            
                            if valid_bubble_cols:
                                bubble_col = st.selectbox("Select Variable for Bubble Size:", valid_bubble_cols)
                                sns.scatterplot(data=combined_marg_df, x=s_col, y=z_col, hue='Sample', palette=palette_dict, size=bubble_col, sizes=(20, 500), alpha=0.5, ax=jg.ax_joint)
                            else:
                                st.warning("No suitable 3rd numeric variable found.")
                                sns.scatterplot(data=combined_marg_df, x=s_col, y=z_col, hue='Sample', palette=palette_dict, s=scatter_dot_size, alpha=0.6, ax=jg.ax_joint)
                        else:
                            sns.scatterplot(data=combined_marg_df, x=s_col, y=z_col, hue='Sample', palette=palette_dict, s=scatter_dot_size, alpha=0.6, ax=jg.ax_joint)
                            
                        # Extract weights for the marginal KDEs
                        w_marg = combined_marg_df['Weight'] if 'Weight' in combined_marg_df.columns else None
                        
                        if globals().get('use_kde', False):
                            sns.kdeplot(data=combined_marg_df, x=s_col, hue='Sample', weights=w_marg, palette=palette_dict, fill=True, alpha=0.3, ax=jg.ax_marg_x, legend=False, linewidth=line_width)
                            sns.kdeplot(data=combined_marg_df, y=z_col, hue='Sample', weights=w_marg, palette=palette_dict, fill=True, alpha=0.3, ax=jg.ax_marg_y, legend=False, linewidth=line_width)
                        else:
                            sns.histplot(data=combined_marg_df, x=s_col, hue='Sample', weights=w_marg, palette=palette_dict, element="poly", fill=True, alpha=0.3, ax=jg.ax_marg_x, legend=False, linewidth=line_width)
                            sns.histplot(data=combined_marg_df, y=z_col, hue='Sample', weights=w_marg, palette=palette_dict, element="poly", fill=True, alpha=0.3, ax=jg.ax_marg_y, legend=False, linewidth=line_width)
                        
                        jg.fig.patch.set_facecolor(bg_color)
                        jg.ax_joint.set_facecolor(bg_color)
                        jg.ax_marg_x.set_facecolor(bg_color)
                        jg.ax_marg_y.set_facecolor(bg_color)
                        
                        jg.ax_joint.set_xlabel("Hydrodynamic Diameter (nm)", color=axes_color, fontsize=label_size)
                        jg.ax_joint.set_ylabel("Zeta Potential (mV)", color=axes_color, fontsize=label_size)
                        jg.ax_joint.tick_params(colors=axes_color, labelsize=label_size, width=axes_width)
                        
                        for spine in jg.ax_joint.spines.values(): 
                            spine.set_color(axes_color)
                            spine.set_linewidth(axes_width)
                            
                        for ax_marg in [jg.ax_marg_x, jg.ax_marg_y]:
                            ax_marg.tick_params(colors=axes_color, width=axes_width)
                            for spine in ax_marg.spines.values():
                                spine.set_color(axes_color)
                                spine.set_linewidth(axes_width)
                                
                        if show_grid: jg.ax_joint.grid(True, linestyle='--', linewidth=0.5, alpha=0.3, color=axes_color)
                        
                        if show_legend and jg.ax_joint.get_legend():
                            handles, labels = jg.ax_joint.get_legend_handles_labels()
                            existing_leg = jg.ax_joint.get_legend()
                            leg_title = existing_leg.get_title().get_text() if existing_leg.get_title() else "Sample"
                            
                            leg = jg.ax_joint.legend(handles=handles, labels=labels, loc=legend_position, fontsize=legend_size, title=leg_title)
                            
                            for text in leg.get_texts(): 
                                text.set_color(axes_color)
                                text.set_fontsize(legend_size)
                            if leg.get_title():
                                leg.get_title().set_color(axes_color)
                                leg.get_title().set_fontsize(legend_size)
                            leg.get_frame().set_facecolor(bg_color)
                            leg.get_frame().set_edgecolor(axes_color)
                            leg.get_frame().set_linewidth(axes_width)
                            
                        elif not show_legend and jg.ax_joint.get_legend():
                            jg.ax_joint.get_legend().remove()

                        st.pyplot(jg.fig)
                        create_download_buttons(jg.fig, "Size_vs_Zeta_Scatter")
                    else:
                        st.error("Could not find both Size and Zeta Potential columns in the selected files to create the scatter plot.")

            st.markdown("---")
            st.subheader("📊 Statistical Comparison (Zeta Potential)")
            if z_entities:
                summary_list = [{"Sample": ent["label"], "Count": len(ent["data"]), "Mean (mV)": round(ent["data"].mean(), 1), "Mode (mV)": calculate_stable_mode(ent["data"]), "SD (mV)": round(ent["data"].std(), 1)} for ent in z_entities]
                st.dataframe(pd.DataFrame(summary_list), use_container_width=True)
                
                if len(z_entities) > 1:
                    st.info("""
                    **📚 Understanding the Statistical Tests:**
                    * **Mann-Whitney U:** Gives a p-value for the shift in the median.
                    * **Anderson-Darling:** Gives a p-value testing if the overall shape and tails of the distributions are different.
                    * **Earth Mover's Distance (EMD):** This does not yield a p-value. Instead, it gives a physical "Distance Score" (in nm or mV). A score of 0.0 means the histograms are identical. The higher the number, the more physical "work" is required to make one curve look like the other.
                    """)
                    st.markdown("*All-vs-All Pairwise Comparisons*")
                    pairwise_list = []
                    for ent_a, ent_b in itertools.combinations(z_entities, 2):
                        row_data = {"Sample A": ent_a["label"], "Sample B": ent_b["label"]}
                        row_data.update(run_stats_comparisons(ent_a["data"], ent_b["data"]))
                        pairwise_list.append(row_data)
                    st.dataframe(pd.DataFrame(pairwise_list), use_container_width=True)

    # ==========================================
    # TAB 3: CONCENTRATION
    # ==========================================
    with tab3:
        st.header("Concentration Analysis")
        st.info("💡 **Note:** The dilution factor (df) can typically be found at the end of the sample's original folder name (e.g., _df250000).")
        
        if not processed_data.get('Concentration'):
            st.warning("No 'Concentration' measurement files detected.")
        else:
            available_conc_channels = list(processed_data['Concentration'].keys())
            active_conc_channels = st.multiselect("Active Concentration Channels:", available_conc_channels, default=available_conc_channels, key="c_toggle")
            
            col_c1, col_c2 = st.columns([1, 3])
            with col_c1:
                fig_width = st.slider("Figure Width", min_value=3.0, max_value=15.0, value=6.0, step=0.5, key="c_figwidth", help="Reduce this value to make the graph squarer when you have very few samples.")
                bar_width = st.slider("Bar/Box Width", min_value=0.1, max_value=1.0, value=0.8, step=0.1, key="c_barwidth", help="Adjust the thickness of the individual bars or boxes.")
                st.markdown("---")
                st.markdown("### 💧 Set Dilution Factors")
                strat_tag = replicate_strategy.split()[0]
                for ch in active_conc_channels:
                    for idx, item in enumerate(processed_data['Concentration'][ch]):
                        if item['active']:
                            item['dilution'] = st.number_input(
                                f"{item['label']} ({ch})", 
                                value=item.get('dilution', 1.0), 
                                format="%.1e", 
                                key=f"dil_tab3_{item['filename']}_{ch}_{idx}_{strat_tag}"
                            )
                st.markdown("---")
                graph_type = st.radio("Graph Style", ["Bar Chart", "Dot Plot (Strip)", "Box Plot"])
                show_sd_conc = True
                if graph_type == "Bar Chart":
                    show_sd_conc = st.checkbox(
                        "Show ±SD Error Bars",
                        value=True,
                        key="c_show_sd",
                        help="Displays standard deviation error bars when technical replicates are averaged."
                    )
                grouping = st.radio("Group By (X-Axis)", ["Channel (Compare Samples)", "Sample (Compare Channels)"])
                
            with col_c2:
                def calc_single_conc(count, true_conc, dilution):
                    if count == 0:
                        return 0.0
                    elif true_conc:
                        machine_df = round(true_conc / (count * 4719.33))
                        machine_df = max(1, machine_df)
                        exact_multiplier = true_conc / (count * machine_df)
                        return count * dilution * exact_multiplier
                    else:
                        return count * dilution * 4719.33

                conc_data = []
                palette_dict = {}
                for ch in active_conc_channels:
                    active_items = [i for i in processed_data['Concentration'][ch] if i['active']]
                    for item in active_items:
                        rep_stats = item.get('replicate_stats')
                        
                        if rep_stats and len(rep_stats) > 1:
                            # Calculate each replicate's exact concentration independently
                            rep_vals = [calc_single_conc(r['count'], r['true_concentration'], item['dilution']) for r in rep_stats]
                            
                            if replicate_strategy == "Average Data (Preserve Scale)":
                                # Feed all replicate rows under the same label -> automatic Mean + SD error bars!
                                for c_val in rep_vals:
                                    conc_data.append({'Channel': ch, 'Sample Label': item['label'], 'Concentration (particles/mL)': c_val, 'Color': item['color']})
                            else:
                                # Sum (Pool) Data -> single summed total (no error bar)
                                conc_data.append({'Channel': ch, 'Sample Label': item['label'], 'Concentration (particles/mL)': sum(rep_vals), 'Color': item['color']})
                        else:
                            c_val = calc_single_conc(len(item['df']), item.get('true_concentration'), item['dilution'])
                            conc_data.append({'Channel': ch, 'Sample Label': item['label'], 'Concentration (particles/mL)': c_val, 'Color': item['color']})
                            
                        palette_dict[ch if grouping == "Sample (Compare Channels)" else item['label']] = item['color']
                            
                if conc_data:
                    df_conc = pd.DataFrame(conc_data)
                    fig_conc, ax_conc = plt.subplots(figsize=(fig_width, 5))
                    fig_conc.patch.set_facecolor(bg_color)
                    ax_conc.set_facecolor(bg_color)
                    
                    x_col = 'Channel' if grouping == "Channel (Compare Samples)" else 'Sample Label'
                    hue_col = 'Sample Label' if grouping == "Channel (Compare Samples)" else 'Channel'
                    
                    if palette_choice == "Custom (Sample Colors)":
                        active_palette = palette_dict
                    else:
                        unique_hues = df_conc[hue_col].unique()
                        palette_name = PALETTES[palette_choice]
                        discrete_palettes = ['colorblind', 'Set1', 'Set2', 'Set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'Paired', 'Accent', 'Dark2', 'tab10', 'tab20']
                        
                        if palette_name in discrete_palettes:
                            hex_colors = sns.color_palette(palette_name, n_colors=max(1, len(unique_hues))).as_hex()
                        else:
                            full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                            if len(unique_hues) == 1:
                                hex_colors = [full_pal[128]]
                            else:
                                indices = np.linspace(0, 255, len(unique_hues)).astype(int)
                                hex_colors = [full_pal[idx] for idx in indices]
                                
                        active_palette = {hue: hex_colors[i] for i, hue in enumerate(unique_hues)}
                    
                    if graph_type == "Bar Chart": sns.barplot(data=df_conc, x=x_col, y='Concentration (particles/mL)', hue=hue_col, palette=active_palette, errorbar='sd' if show_sd_conc else None, capsize=0.1, err_kws={'linewidth': line_width, 'color': axes_color}, ax=ax_conc, edgecolor=axes_color, linewidth=line_width, width=bar_width)
                    elif graph_type == "Dot Plot (Strip)": sns.stripplot(data=df_conc, x=x_col, y='Concentration (particles/mL)', hue=hue_col, palette=active_palette, dodge=True, size=8, ax=ax_conc, edgecolor=axes_color, linewidth=line_width/2)
                    elif graph_type == "Box Plot": sns.boxplot(data=df_conc, x=x_col, y='Concentration (particles/mL)', hue=hue_col, palette=active_palette, ax=ax_conc, fliersize=5, linewidth=line_width, width=bar_width)
                    
                    apply_custom_style(ax_conc, "Total Particle Concentration", x_col, "Concentration (particles/mL)", None, bg_color, axes_color, show_grid, draw_legend=show_legend)
                    
                    if grouping == "Sample (Compare Channels)":
                        plt.setp(ax_conc.get_xticklabels(), rotation=45, ha="right")
                    
                    if show_legend and ax_conc.get_legend():
                        leg = ax_conc.get_legend()
                        leg.set_title(hue_col)
                        leg.get_title().set_color(axes_color)
                        leg.get_title().set_fontsize(legend_size)
                    st.pyplot(fig_conc)
                    create_download_buttons(fig_conc, "Concentration_Plot")

            st.markdown("---")
            st.subheader("📊 Concentration Data")
            if conc_data:
                df_summary = df_conc.groupby(['Channel', 'Sample Label']).agg(
                    Replicates=('Concentration (particles/mL)', 'count'), 
                    Mean_Concentration=('Concentration (particles/mL)', 'mean'), 
                    SD_Concentration=('Concentration (particles/mL)', 'std')
                ).reset_index()
                df_summary['Mean_Concentration'] = df_summary['Mean_Concentration'].apply(lambda x: f"{x:.2e}")
                df_summary['SD_Concentration'] = df_summary['SD_Concentration'].fillna(0).apply(lambda x: f"{x:.2e}")
                st.dataframe(df_summary, use_container_width=True)

    # ==========================================
    # TAB 4: POPULATION ANALYSIS (GMM)
    # ==========================================
    with tab4:
        st.header("Advanced Population Analysis")
        st.markdown("This module calculates GMM sub-populations, stats, and positivity rates for a selected sample.")
        
        if not processed_data['Size']:
            st.warning("No 'Size' measurement files detected.")
        else:
            def get_clean_sample_name(label, ch):
                if label.startswith(f"{ch} - "):
                    return label[len(f"{ch} - "):]
                elif label.startswith(f"{ch} (") and label.endswith(")"):
                    return label[len(f"{ch} ("):-1]
                return label

            # Build ordered list of unique active sample names across all Size channels
            sample_options = []
            for ch_items in processed_data['Size'].values():
                for item in ch_items:
                    if item['active']:
                        s_name = get_clean_sample_name(item['label'], next((c for c, lst in processed_data['Size'].items() if item in lst), ""))
                        if s_name not in sample_options:
                            sample_options.append(s_name)

            if not sample_options:
                st.info("No active 'Size' samples available. Enable at least one sample in the customization menu above.")
            else:
                all_combined_label = "All Active Samples (Combined)"
                dropdown_choices = sample_options + [all_combined_label] if len(sample_options) > 1 else sample_options
                
                sel_col1, sel_col2 = st.columns(2)
                with sel_col1:
                    selected_gmm_sample = st.selectbox(
                        "Select Sample for GMM Analysis:",
                        dropdown_choices,
                        key="gmm_sample_select"
                    )
                with sel_col2:
                    available_gmm_channels = list(processed_data['Size'].keys())
                    active_gmm_channels = st.multiselect(
                        "Select Channels for GMM Analysis:",
                        available_gmm_channels,
                        default=available_gmm_channels,
                        key="gmm_toggle"
                    )
                
                col_set1, col_set2 = st.columns([1, 3])
                with col_set1:
                    max_pops = st.number_input("Max Populations to Test", 1, 6, 4, key="gmm_maxpops")
                    gmm_bin_width = st.slider("GMM Histogram Bin Width (nm)", min_value=1, max_value=50, value=10, step=1, key="gmm_binwidth")
                    gmm_x_max = st.number_input("GMM X-Axis Max", 100, 2000, 500, key="gmm_xmax")
                    run_gmm_btn = st.button("🚀 Run Population Analysis", use_container_width=True)
                
                if run_gmm_btn:
                    st.session_state['gmm_run'] = True

                if st.session_state.get('gmm_run', False) and active_gmm_channels:
                    with st.spinner(f"Calculating Gaussian Mixture Models for {selected_gmm_sample}..."):
                        gmm_results = {}
                        master_feature_col = None
                        
                        for ch in active_gmm_channels:
                            if selected_gmm_sample == all_combined_label:
                                active_items = [i for i in processed_data['Size'][ch] if i['active']]
                            else:
                                active_items = [
                                    i for i in processed_data['Size'][ch]
                                    if i['active'] and get_clean_sample_name(i['label'], ch) == selected_gmm_sample
                                ]
                            if not active_items: continue
                            
                            df_clean = pd.concat([i['df'] for i in active_items], ignore_index=True)
                            base_color = active_items[0]['color']
                            filenames_used = [i['filename'] for i in active_items]
                            
                            feature_col = find_data_column(df_clean, ['particle size', 'size', 'diameter'])
                            if not feature_col: continue
                            if master_feature_col is None: master_feature_col = feature_col
                            
                            df_clean[feature_col] = pd.to_numeric(df_clean[feature_col], errors='coerce')
                            df_clean = df_clean.dropna(subset=[feature_col]).copy()
                            df_clean = df_clean[df_clean[feature_col] > 0]
                            if len(df_clean) < 2: continue
                            
                            effective_max_pops = min(max_pops, len(df_clean))
                            X_log = np.log(df_clean[[feature_col]].values)
                            bic_scores, models = [], []
                            for n in range(1, effective_max_pops + 1):
                                gmm = GaussianMixture(n_components=n, random_state=42)
                                gmm.fit(X_log)
                                bic_scores.append(gmm.bic(X_log))
                                models.append(gmm)
                                
                            best_n = np.argmin(bic_scores) + 1
                            df_clean['Population'] = models[best_n - 1].predict(X_log) + 1
                            total_particles = len(df_clean)
                            
                            summary = df_clean.groupby('Population')[feature_col].agg(
                                Mean='mean', Median=np.median, Mode=calculate_stable_mode, 
                                SD='std', MAD=get_mad, Count='count', Span=get_span, FWHM=get_fwhm_from_kde
                            )
                            summary['Percentage (%)'] = (summary['Count'] / total_particles) * 100
                            
                            summary['Mean (nm)'] = summary['Mean'].round(1)
                            summary['Median (nm)'] = summary['Median'].round(1)
                            summary['Mode (nm)'] = summary['Mode'].round(1)
                            summary['SD (nm)'] = summary['SD'].round(1)
                            summary['MAD (nm)'] = summary['MAD'].round(1)
                            summary['Span'] = summary['Span'].round(3)
                            summary['FWHM (nm)'] = summary['FWHM'].round(1)
                            summary = summary.drop(columns=['Mean', 'Median', 'Mode', 'SD', 'MAD', 'FWHM']).reset_index()
                            summary.insert(0, 'Channel', ch)
                            
                            gmm_results[ch] = {
                                'df': df_clean, 'summary': summary, 'bic': bic_scores, 
                                'best_n': best_n, 'color': base_color, 'filenames': filenames_used,
                                'feature_col': feature_col, 'tested_pops': effective_max_pops
                            }
                        
                        if not gmm_results:
                            st.warning(f"No valid particles found for '{selected_gmm_sample}' in the selected channels.")
                        else:
                            global_stats_list = []
                            scatter_data = gmm_results['Scatter']['df'][gmm_results['Scatter']['feature_col']].dropna() if 'Scatter' in gmm_results else None
                            
                            for ch, res in gmm_results.items():
                                f_col = res['feature_col']
                                ch_data = res['df'][f_col].dropna()
                                ch_count = len(ch_data)
                                ch_median = ch_data.median()
                                pos_rate_str = "N/A"
                                stat_results = {}
                                
                                if ch != 'Scatter' and scatter_data is not None:
                                    pos_rate = (ch_count / len(scatter_data)) * 100
                                    pos_rate_str = f"{pos_rate:.1f}%*"
                                    stat_results = run_stats_comparisons(scatter_data, ch_data)
                                
                                global_row = {'Sample': selected_gmm_sample, 'Channel': ch, 'Total Particle Count': ch_count, 'Global Median Size (nm)': round(ch_median, 2), 'Positivity Rate': pos_rate_str}
                                global_row.update(stat_results)
                                global_stats_list.append(global_row)
                            
                            st.markdown(f"### 📊 Global Overview — {selected_gmm_sample}")
                            if len(gmm_results) > 1: st.caption("* Positivity rate is calculated by particle count ratios, not true co-localization.")
                            st.dataframe(pd.DataFrame(global_stats_list), use_container_width=True)
                            
                            st.markdown(f"### 🧬 Sub-Population Details — {selected_gmm_sample}")
                            for ch in gmm_results:
                                st.markdown(f"**{ch} Channel Breakdown:**")
                                st.dataframe(gmm_results[ch]['summary'], use_container_width=True)
                            
                            min_val_ext, max_val_ext = 0, gmm_x_max
                            x_vals_ext = np.linspace(min_val_ext, max_val_ext, 500)
                            master_curves = pd.DataFrame({'Hydrodynamic Diameter (nm)': x_vals_ext})
                            bins_ext = np.arange(min_val_ext, max_val_ext + gmm_bin_width, gmm_bin_width)
                            master_hists = pd.DataFrame({'Bin_Start (nm)': bins_ext[:-1], 'Bin_End (nm)': bins_ext[1:]})
                            
                            for ch, res in gmm_results.items():
                                df_ch, f_col, best_n = res['df'], res['feature_col'], res['best_n']
                                if len(df_ch) > 1: master_curves[f'{ch}_Total_Density'] = gaussian_kde(df_ch[f_col])(x_vals_ext) * len(df_ch)
                                master_hists[f'{ch}_Total_Count'], _ = np.histogram(df_ch[f_col], bins=bins_ext)
                                for pop in range(1, best_n + 1):
                                    pop_data = df_ch[df_ch['Population'] == pop][f_col]
                                    if len(pop_data) > 1: master_curves[f'{ch}_Pop_{pop}_Density'] = gaussian_kde(pop_data)(x_vals_ext) * len(pop_data)
                                    counts_pop, _ = np.histogram(pop_data, bins=bins_ext)
                                    master_hists[f'{ch}_Pop_{pop}_Count'] = counts_pop

                            safe_sample_slug = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in selected_gmm_sample).strip('_')
                            dynamic_excel_name = f"{safe_sample_slug}_Population_Analysis.xlsx"
                            excel_buffer = io.BytesIO()
                            with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                                pd.concat([pd.DataFrame(global_stats_list), pd.DataFrame({'Sample': ['*Positivity result not based on colocalization analysis']})], ignore_index=True).to_excel(writer, sheet_name='1_Global_Stats', index=False)
                                pd.concat([res['summary'] for res in gmm_results.values()], ignore_index=True).to_excel(writer, sheet_name='2_Population_Summary', index=False)
                                max_tested = max(res['tested_pops'] for res in gmm_results.values())
                                master_bic = pd.DataFrame({'Number of Populations Tested': range(1, max_tested + 1)})
                                for ch, res in gmm_results.items():
                                    padded_bic = res['bic'] + [np.nan] * (max_tested - len(res['bic']))
                                    master_bic[f'{ch} BIC Score'] = padded_bic
                                master_bic.to_excel(writer, sheet_name='3_BIC_Scores', index=False)
                                master_curves.to_excel(writer, sheet_name='4_Graph_Curves', index=False)
                                master_hists.to_excel(writer, sheet_name='5_Histogram_Data', index=False)

                            num_channels = len(gmm_results)
                            
                            if num_channels == 1:
                                # --- 1-CHANNEL LAYOUT (Strictly 1 Row) ---
                                fig_gmm = plt.figure(figsize=(14, 5))
                                fig_gmm.patch.set_facecolor(bg_color)
                                
                                ax1 = plt.subplot(1, 2, 1)
                                ax2 = plt.subplot(1, 2, 2)
                                
                                ch, res = list(gmm_results.items())[0]
                                tested_range = range(1, res['tested_pops'] + 1)
                                ax1.plot(tested_range, res['bic'], marker='o', linestyle='-', color=res['color'])
                                ax1.set_xticks(tested_range)  
                                apply_custom_style(ax1, 'Model Scoring (Lowest BIC Wins)', 'Populations Tested', 'BIC Score', None, bg_color, axes_color, show_grid, draw_legend=False)
                                
                                min_bic, max_bic = min(res['bic']), max(res['bic'])
                                margin = (max_bic - min_bic) * 0.05 if max_bic != min_bic else abs(max_bic) * 0.05 + 1
                                ax1.set_ylim(min_bic - margin, max_bic + margin)
                                
                                res['df']['Pop_Label'] = res['df']['Population'].astype(str)
                                pops = np.sort(res['df']['Pop_Label'].unique())
                                
                                palette_name = PALETTES[palette_choice] if palette_choice != "Custom (Sample Colors)" else "viridis"
                                discrete_palettes = ['colorblind', 'set1', 'set2', 'set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'paired', 'accent', 'dark2', 'tab10', 'tab20']
                                
                                if palette_name.lower() in discrete_palettes:
                                    exact_colors = sns.color_palette(palette_name, n_colors=max(1, len(pops))).as_hex()
                                    pop_color_dict = {pop: exact_colors[idx] for idx, pop in enumerate(pops)}
                                else:
                                    full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                                    if len(pops) == 1:
                                        pop_color_dict = {pops[0]: full_pal[128]}
                                    else:
                                        indices = np.linspace(0, 255, len(pops)).astype(int)
                                        pop_color_dict = {pop: full_pal[idx] for pop, idx in zip(pops, indices)}
                                
                                for pop in pops:
                                    p_data = res['df'][res['df']['Pop_Label'] == pop][res['feature_col']].dropna()
                                    if len(p_data) == 0: continue
                                    c = pop_color_dict[pop]
                                    
                                    if use_kde and len(p_data) > 1:
                                        x_line = x_vals_ext
                                        y_line = gaussian_kde(p_data)(x_vals_ext) * len(p_data) * gmm_bin_width
                                    else:
                                        counts, edges = np.histogram(p_data, bins=bins_ext)
                                        centers = edges[:-1] + (gmm_bin_width / 2)
                                        x_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                                        y_line = np.concatenate(([0], counts, [0]))
                                    
                                    pop_lbl = f"Pop {pop}"
                                    if display_style in ["Histogram Only", "Both (Bar + Curve)"]:
                                        ax2.hist(p_data, bins=bins_ext, histtype='step', color=c, linewidth=line_width, label=f"{pop_lbl} (Bars)" if display_style == "Histogram Only" else None)
                                        ax2.hist(p_data, bins=bins_ext, histtype='stepfilled', color=c, alpha=0.2, linewidth=0)
                                        
                                    if display_style in ["Smooth Curve Only", "Both (Bar + Curve)"]:
                                        ax2.plot(x_line, y_line, color=c, linestyle='-', linewidth=line_width, label=pop_lbl)
                                        if display_style == "Smooth Curve Only":
                                            ax2.fill_between(x_line, 0, y_line, color=c, alpha=0.1)

                                if central_marker != "None":
                                    for pop in pops:
                                        p_data = res['df'][res['df']['Pop_Label'] == pop][res['feature_col']].dropna()
                                        if len(p_data) > 1:
                                            val = None
                                            if central_marker == "Mean": val = p_data.mean()
                                            elif central_marker == "Median": val = p_data.median()
                                            elif central_marker == "Mode": val = calculate_stable_mode(p_data)
                                            
                                            if val is not None and pd.notna(val):
                                                ax2.axvline(val, color=pop_color_dict[pop], linestyle='--', linewidth=line_width, zorder=5)
                                
                                apply_custom_style(ax2, f"{selected_gmm_sample} ({ch}): {res['best_n']} Populations", "Hydrodynamic Diameter (nm)", "Count", (0, gmm_x_max), bg_color, axes_color, show_grid, draw_legend=show_legend)
                                
                            else:
                                # --- MULTI-CHANNEL LAYOUT (Strict Grid Layout) ---
                                total_rows = num_channels + 1
                                fig_gmm = plt.figure(figsize=(14, 5 * total_rows))
                                fig_gmm.patch.set_facecolor(bg_color)
                                
                                gs = fig_gmm.add_gridspec(total_rows, 2)
                                ax1 = fig_gmm.add_subplot(gs[0, 0])
                                ax2 = fig_gmm.add_subplot(gs[0, 1])
                                
                                max_tested = max(res['tested_pops'] for res in gmm_results.values())
                                for ch, res in gmm_results.items():
                                    c = res['color']
                                    ax1.plot(range(1, res['tested_pops'] + 1), res['bic'], marker='o', linestyle='-', color=c, label=ch)
                                    plot_custom_distribution(ax2, res['df'], res['feature_col'], bins_ext, x_vals_ext, gmm_bin_width, c, '-', line_width, ch, display_style)
                                
                                ax1.set_xticks(range(1, max_tested + 1)) 
                                apply_custom_style(ax1, 'Model Scoring (Lowest BIC Wins)', 'Populations Tested', 'BIC Score', None, bg_color, axes_color, show_grid, draw_legend=False)
                                
                                all_bics = [b for r in gmm_results.values() for b in r['bic']]
                                min_bic, max_bic = min(all_bics), max(all_bics)
                                margin = (max_bic - min_bic) * 0.05 if max_bic != min_bic else abs(max_bic) * 0.05 + 1
                                ax1.set_ylim(min_bic - margin, max_bic + margin)
                                
                                apply_custom_style(ax2, f"{selected_gmm_sample} — Channel Overlay", "Hydrodynamic Diameter (nm)", "Count", (0, gmm_x_max), bg_color, axes_color, show_grid, draw_legend=show_legend)
                                
                                for i, (ch, res) in enumerate(gmm_results.items()):
                                    ax_sub = fig_gmm.add_subplot(gs[i + 1, :])
                                    
                                    res['df']['Pop_Label'] = res['df']['Population'].astype(str)
                                    pops = np.sort(res['df']['Pop_Label'].unique())
                                    
                                    palette_name = PALETTES[palette_choice] if palette_choice != "Custom (Sample Colors)" else "viridis"
                                    discrete_palettes = ['colorblind', 'set1', 'set2', 'set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'paired', 'accent', 'dark2', 'tab10', 'tab20']
                                    
                                    if palette_name.lower() in discrete_palettes:
                                        exact_colors = sns.color_palette(palette_name, n_colors=max(1, len(pops))).as_hex()
                                        pop_color_dict = {pop: exact_colors[idx] for idx, pop in enumerate(pops)}
                                    else:
                                        full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                                        if len(pops) == 1:
                                            pop_color_dict = {pops[0]: full_pal[128]}
                                        else:
                                            indices = np.linspace(0, 255, len(pops)).astype(int)
                                            pop_color_dict = {pop: full_pal[idx] for pop, idx in zip(pops, indices)}
                                    
                                    for pop in pops:
                                        p_data = res['df'][res['df']['Pop_Label'] == pop][res['feature_col']].dropna()
                                        if len(p_data) == 0: continue
                                        c = pop_color_dict[pop]
                                        
                                        if use_kde and len(p_data) > 1:
                                            x_line = x_vals_ext
                                            y_line = gaussian_kde(p_data)(x_vals_ext) * len(p_data) * gmm_bin_width
                                        else:
                                            counts, edges = np.histogram(p_data, bins=bins_ext)
                                            centers = edges[:-1] + (gmm_bin_width / 2)
                                            x_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                                            y_line = np.concatenate(([0], counts, [0]))
                                        
                                        pop_lbl = f"Pop {pop}"
                                        if display_style in ["Histogram Only", "Both (Bar + Curve)"]:
                                            ax_sub.hist(p_data, bins=bins_ext, histtype='step', color=c, linewidth=line_width, label=f"{pop_lbl} (Bars)" if display_style == "Histogram Only" else None)
                                            ax_sub.hist(p_data, bins=bins_ext, histtype='stepfilled', color=c, alpha=0.2, linewidth=0)
                                            
                                        if display_style in ["Smooth Curve Only", "Both (Bar + Curve)"]:
                                            ax_sub.plot(x_line, y_line, color=c, linestyle='-', linewidth=line_width, label=pop_lbl)
                                            if display_style == "Smooth Curve Only":
                                                ax_sub.fill_between(x_line, 0, y_line, color=c, alpha=0.1)
                                    
                                    if central_marker != "None":
                                        for pop in pops:
                                            p_data = res['df'][res['df']['Pop_Label'] == pop][res['feature_col']].dropna()
                                            if len(p_data) > 1:
                                                val = None
                                                if central_marker == "Mean": val = p_data.mean()
                                                elif central_marker == "Median": val = p_data.median()
                                                elif central_marker == "Mode": val = calculate_stable_mode(p_data)
                                                
                                                if val is not None and pd.notna(val):
                                                    ax_sub.axvline(val, color=pop_color_dict[pop], linestyle='--', linewidth=line_width, zorder=5)
                                                    
                                    apply_custom_style(ax_sub, f"Sub-population Breakdown: {ch} ({res['best_n']} Populations Found)", "Hydrodynamic Diameter (nm)", "Count", (0, gmm_x_max), bg_color, axes_color, show_grid, draw_legend=show_legend)

                            plt.tight_layout()
                            st.pyplot(fig_gmm)
                            create_download_buttons(fig_gmm, f"GMM_Population_Analysis_{safe_sample_slug}")
                            
                            st.download_button(
                                label="📥 Download Excel Statistics Data",
                                data=excel_buffer.getvalue(),
                                file_name=dynamic_excel_name,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )

    # ==========================================
    # TAB 5: COLOCALIZATION
    # ==========================================
    with tab5:
        st.header("Colocalization Analysis")
        use_palette_t5 = st.checkbox("🎨 Override default colors with sidebar palette", key="tab5_color_override")

        if not processed_data.get('Colocalization'):
            st.warning("No 'Colocalization' measurement files detected.")
        else:
            st.info("""💡 **Note:** Pie charts display the percentage of unique particles colocalized versus particles detected strictly in a single channel.
            Your percentages may differ slightly from ZetaSphere's pdf report. This is expected! This app displays the percentages of all your raw data, while ZetaSphere applies a diffussion correction multiplier to compensate for small particles drifting out of the camera's field of view.""")
            
            active_coloc_items = []
            for ch, items in processed_data['Colocalization'].items():
                for item in items:
                    if item['active']:
                        active_coloc_items.append((ch, item))
            
            if not active_coloc_items:
                st.info("No active Colocalization data to plot.")
            else:
                # --- NEW: Tab 5 Override Checkbox ---
                
                coloc_summary = []
                plot_data_list = []  # Stores data to generate the master grid later
                cols = st.columns(3)
                
                for idx, (ch_group, item) in enumerate(active_coloc_items):
                    df = item['df']
                    ch_col = find_data_column(df, ['channel'])
                    coloc_col = find_data_column(df, ['colocalised', 'colocalized'])
                    
                    if ch_col and coloc_col:
                        name_lower = item['filename'].lower()
                        found = []
                        for code, (c_name, color) in DEFAULT_CHANNELS.items():
                            id_pos = name_lower.find(code.lower())
                            if id_pos != -1: found.append((id_pos, c_name, color))
                        found.sort()
                        
                        ch1_name = found[0][1] if len(found) >= 1 else "Channel 1"
                        ch2_name = found[1][1] if len(found) >= 2 else "Channel 2"
                        
                        # --- FIXED: Mathematical Override for True Full Spectrum (Tab 5) ---
                        if use_palette_t5:
                            # Fallback to viridis if they accidentally leave it on Custom Sample Colors
                            palette_name = PALETTES[palette_choice] if palette_choice != "Custom (Sample Colors)" else "viridis"
                            discrete_palettes = ['colorblind', 'Set1', 'Set2', 'Set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'Paired', 'Accent', 'Dark2', 'tab10', 'tab20']
                            
                            if palette_name in discrete_palettes:
                                custom_colors = sns.color_palette(palette_name, n_colors=3).as_hex()
                            else:
                                full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                                # We always need exactly 3 colors for colocalization pie charts
                                indices = np.linspace(0, 255, 3).astype(int)
                                custom_colors = [full_pal[idx] for idx in indices]
                                
                            ch1_color = custom_colors[0]
                            ch2_color = custom_colors[1]
                            coloc_color = custom_colors[2]
                        else:
                            ch1_color = found[0][2] if len(found) >= 1 else "#4169E1"
                            ch2_color = found[1][2] if len(found) >= 2 else "#228B22"
                            coloc_color = "#FFD700"
                        
                        is_coloc = df[coloc_col].astype(str).str.strip().str.upper().isin(['TRUE', '1', '1.0'])
                        
                        unique_chs = df[ch_col].dropna().unique()
                        ch1_val = unique_chs[0] if len(unique_chs) > 0 else 1
                        ch2_val = unique_chs[1] if len(unique_chs) > 1 else 2
                        
                        ch1_mask = df[ch_col] == ch1_val
                        ch2_mask = df[ch_col] == ch2_val
                        
                        coloc_events = max(df[is_coloc & ch1_mask].shape[0], df[is_coloc & ch2_mask].shape[0])
                        ch1_only = df[~is_coloc & ch1_mask].shape[0]
                        ch2_only = df[~is_coloc & ch2_mask].shape[0]
                        
                        total_unique = coloc_events + ch1_only + ch2_only
                        if total_unique == 0: continue
                        
                        sizes = [ch1_only, ch2_only, coloc_events]
                        labels = [f"Only {ch1_name}", f"Only {ch2_name}", "Colocalized"]
                        colors = [ch1_color, ch2_color, coloc_color]
                        
                        plot_sizes = [s for s in sizes if s > 0]
                        plot_labels = [l for s, l in zip(sizes, labels) if s > 0]
                        plot_colors = [c for s, c in zip(sizes, colors) if s > 0]
                        
                        # Save for the Master Grid
                        plot_data_list.append({
                            'title': item['label'], 'sizes': plot_sizes, 
                            'labels': plot_labels, 'colors': plot_colors
                        })
                        
                        fig, ax = plt.subplots(figsize=(6, 5) if show_legend else (5, 5))
                        fig.patch.set_facecolor(bg_color)
                        
                        # Safely define legend size
                        leg_size = legend_size if 'legend_size' in locals() else label_size

                        # Swap external text for a legend if the user has requested it
                        pie_labels = None if show_legend else plot_labels
                        
                        wedges, texts, autotexts = ax.pie(
                            plot_sizes, labels=pie_labels, autopct='%1.1f%%', colors=plot_colors, 
                            startangle=140, textprops={'color': axes_color, 'fontsize': label_size}, 
                            wedgeprops={'edgecolor': axes_color, 'linewidth': line_width},
                            radius=1.0 # Force absolute radius
                        )
                        
                        # --- FIXED: Lock axes limits so text doesn't auto-shrink the pie ---
                        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5))
                        
                        if show_legend:
                            # --- FIXED: Inject leg_size into the legend and axes_width to its frame ---
                            legend = ax.legend(wedges, plot_labels, loc="center left", bbox_to_anchor=(1, 0.5), facecolor=bg_color, edgecolor=axes_color, labelcolor=axes_color, fontsize=leg_size)
                            legend.get_frame().set_linewidth(axes_width)
                            
                        ax.set_title(item['label'], color=axes_color, fontweight='bold', fontsize=title_size)
                        
                        # Render pie chart and Individual Download Buttons inside the column
                        with cols[idx % 3]:
                            st.pyplot(fig)
                            safe_filename = f"Colocalization_{item['label'].replace(' ', '_')}"
                            create_download_buttons(fig, safe_filename)
                            plt.close(fig)
                        
                        coloc_summary.append({
                            "Sample Label": item['label'],
                            f"Only {ch1_name} Count": ch1_only,
                            f"Only {ch2_name} Count": ch2_only,
                            "Colocalized Count": coloc_events,
                            "Total Unique Particles": total_unique,
                            "Colocalized (%)": round((coloc_events / total_unique) * 100, 1) if total_unique > 0 else 0
                        })
                    else:
                        st.warning(f"File {item['filename']} is missing 'Channel' or 'Colocalised' columns.")
                        
                # --- NEW: Master Grid Generator ---
                if plot_data_list:
                    st.markdown("---")
                    st.subheader("🖼️ Download Master Grid")
                    st.markdown("Export all active pie charts combined into a single, high-resolution panel:")
                    
                    n_plots = len(plot_data_list)
                    cols_grid = min(3, n_plots)
                    rows_grid = (n_plots + cols_grid - 1) // cols_grid
                    
                    # Expand width slightly to accommodate legends without squeezing the circles
                    master_width = (6 if show_legend else 5) * cols_grid
                    fig_master = plt.figure(figsize=(master_width, 5 * rows_grid))
                    fig_master.patch.set_facecolor(bg_color)
                    
                    # Safely define legend size for master grid too
                    leg_size = legend_size if 'legend_size' in locals() else label_size
                    
                    for i, p_data in enumerate(plot_data_list):
                        ax_m = fig_master.add_subplot(rows_grid, cols_grid, i + 1)
                        pie_labels_m = None if show_legend else p_data['labels']
                        
                        wedges_m, texts_m, autotexts_m = ax_m.pie(
                            p_data['sizes'], labels=pie_labels_m, autopct='%1.1f%%', 
                            colors=p_data['colors'], startangle=140, 
                            textprops={'color': axes_color, 'fontsize': label_size},
                            wedgeprops={'edgecolor': axes_color, 'linewidth': line_width},
                            radius=1.0 # Force absolute radius
                        )
                        
                        # --- FIXED: Lock axes limits for the Master Grid too ---
                        ax_m.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5))
                        
                        ax_m.set_title(p_data['title'], color=axes_color, fontweight='bold', fontsize=title_size)
                        
                        if show_legend:
                            # --- FIXED: Inject leg_size into the master grid legend ---
                            legend_m = ax_m.legend(wedges_m, p_data['labels'], loc="center left", bbox_to_anchor=(1, 0.5), facecolor=bg_color, edgecolor=axes_color, labelcolor=axes_color, fontsize=leg_size)
                            legend_m.get_frame().set_linewidth(axes_width)
                    
                    # Ensure legends don't get cut off from the edges of the image
                    plt.tight_layout()
                    create_download_buttons(fig_master, "Colocalization_Master_Grid")
                    plt.close(fig_master)
                        
                st.markdown("---")
                st.subheader("📊 Colocalization Data Summary")
                if coloc_summary:
                    st.dataframe(pd.DataFrame(coloc_summary), use_container_width=True)

    # ==========================================
    # TAB 6: COLOCALIZATION QUALITY
    # ==========================================
    with tab6:
        st.header("Colocalization Quality & Morphology")
        
        col_t6_1, col_t6_2 = st.columns([1, 2])
        with col_t6_1:
            use_palette_t6 = st.checkbox("🎨 Override default colors with sidebar palette", key="tab6_color_override")
        with col_t6_2:
            # --- FIXED: Added the missing slider to control the polygon bins! ---
            coloc_bin_width = st.slider("Size Shift Bin Width (nm)", min_value=1, max_value=50, value=25, key="t6_bin")
        
        if not processed_data.get('Colocalization'):
            st.warning("No 'Colocalization' measurement files detected.")
        else:
            active_coloc_items = [item for items in processed_data['Colocalization'].values() for item in items if item['active']]
            
            if not active_coloc_items:
                st.info("No active Colocalization data to plot.")
            else:
                for idx, item in enumerate(active_coloc_items):
                    df = item['df'].copy()
                    
                    ch_col = find_data_column(df, ['channel'])
                    coloc_col = find_data_column(df, ['colocalised', 'colocalized'])
                    pos_col = find_data_column(df, ['position'])
                    x_col = find_data_column(df, ['xc'])
                    y_col = find_data_column(df, ['yc'])
                    int_col = find_data_column(df, ['mean intensity'])
                    ar_col = find_data_column(df, ['aspect ratio'])
                    size_col = find_data_column(df, ['particle size'])
                    
                    if not all([ch_col, coloc_col, pos_col, x_col, y_col, int_col, ar_col, size_col]):
                        st.warning(f"File {item['filename']} is missing required morphology/coordinate columns.")
                        continue
                        
                    st.subheader(f"Data for: {item['label']}")
                    
                    coloc_df = df[df[coloc_col].astype(str).str.strip().str.upper().isin(['TRUE', '1', '1.0'])]
                    
                    unique_chs = df[ch_col].dropna().unique()
                    if len(unique_chs) < 2: continue
                    ch1_val, ch2_val = unique_chs[0], unique_chs[1]
                    
                    matched_pairs = []
                    
                    for pos in coloc_df[pos_col].unique():
                        pos_data = coloc_df[coloc_df[pos_col] == pos]
                        c1_data = pos_data[pos_data[ch_col] == ch1_val]
                        c2_data = pos_data[pos_data[ch_col] == ch2_val]
                        
                        if c1_data.empty or c2_data.empty: continue
                        
                        x1, y1 = c1_data[x_col].values, c1_data[y_col].values
                        x2, y2 = c2_data[x_col].values, c2_data[y_col].values
                        
                        dist_matrix = np.sqrt((x1[:, np.newaxis] - x2)**2 + (y1[:, np.newaxis] - y2)**2)
                        
                        for i in range(dist_matrix.shape[0]):
                            min_idx = np.argmin(dist_matrix[i])
                            
                            matched_pairs.append({
                                'C1_Intensity': c1_data.iloc[i][int_col],
                                'C2_Intensity': c2_data.iloc[min_idx][int_col],
                                'Colocalized_AR': (c1_data.iloc[i][ar_col] + c2_data.iloc[min_idx][ar_col]) / 2,
                                'Colocalized_Size': (c1_data.iloc[i][size_col] + c2_data.iloc[min_idx][size_col]) / 2
                            })
                                
                    matched_df = pd.DataFrame(matched_pairs)
                    
                    if matched_df.empty:
                        st.warning("No colocalized pairs could be matched within the given Link Radius.")
                        continue
                        
                    w = (fig_width * 2) if 'fig_width' in locals() else 12
                    h = fig_height if 'fig_height' in locals() else 5
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(w, h))
                    fig.patch.set_facecolor(bg_color)
                    
                    leg_size = legend_size if 'legend_size' in locals() else label_size
                    
                    sns.regplot(data=matched_df, x='C1_Intensity', y='C2_Intensity', ax=ax1, scatter_kws={'alpha': 0.5}, color='#FFD700', line_kws={'linewidth': line_width})
                    ax1.set_title("Dye Stoichiometry", color=axes_color, fontweight='bold', fontsize=title_size)
                    ax1.set_xlabel("Channel 1 Mean Intensity", color=axes_color, fontsize=label_size)
                    ax1.set_ylabel("Channel 2 Mean Intensity", color=axes_color, fontsize=label_size)
                    
                    name_lower = item['filename'].lower()
                    found = []
                    for code, (c_name, color) in DEFAULT_CHANNELS.items():
                        id_pos = name_lower.find(code.lower())
                        if id_pos != -1: found.append((id_pos, c_name, color))
                    found.sort()
                    
                    ch1_name = found[0][1] if len(found) >= 1 else "Channel 1"
                    ch2_name = found[1][1] if len(found) >= 2 else "Channel 2"
                    
                    if use_palette_t6:
                        palette_name = PALETTES[palette_choice] if palette_choice != "Custom (Sample Colors)" else "viridis"
                        discrete_palettes = ['colorblind', 'Set1', 'Set2', 'Set3', 'deep', 'muted', 'bright', 'pastel', 'dark', 'Paired', 'Accent', 'Dark2', 'tab10', 'tab20']
                        
                        if palette_name in discrete_palettes:
                            custom_colors = sns.color_palette(palette_name, n_colors=3).as_hex()
                        else:
                            full_pal = sns.color_palette(palette_name, n_colors=256).as_hex()
                            indices = np.linspace(0, 255, 3).astype(int)
                            custom_colors = [full_pal[idx] for idx in indices]
                            
                        ch1_color = custom_colors[0]
                        ch2_color = custom_colors[1]
                        coloc_color = custom_colors[2]
                    else:
                        ch1_color = found[0][2] if len(found) >= 1 else "#4169E1"
                        ch2_color = found[1][2] if len(found) >= 2 else "#228B22"
                        coloc_color = "#FFD700" 
                        
                    palette_colors = [ch1_color, ch2_color, coloc_color]

                    single_c1 = df[(df[ch_col] == ch1_val) & (~df[coloc_col].astype(str).str.strip().str.upper().isin(['TRUE', '1', '1.0']))]
                    single_c2 = df[(df[ch_col] == ch2_val) & (~df[coloc_col].astype(str).str.strip().str.upper().isin(['TRUE', '1', '1.0']))]
                    
                    morph_df = pd.DataFrame({
                        'Group': [f'Only {ch1_name}']*len(single_c1) + [f'Only {ch2_name}']*len(single_c2) + ['Colocalized']*len(matched_df),
                        'Size': pd.concat([single_c1[size_col], single_c2[size_col], matched_df['Colocalized_Size']], ignore_index=True)
                    })
                    
                    # --- FIXED: Custom Density Polygon Plotting (Clean Edges) ---
                    max_size = morph_df['Size'].max() if pd.notna(morph_df['Size'].max()) else 1000
                    bins_t6 = np.arange(0, max_size + coloc_bin_width, coloc_bin_width)
                    
                    # --- FIXED: Dynamic Density Plotting (KDE vs Polygon) ---
                    max_size = morph_df['Size'].max() if pd.notna(morph_df['Size'].max()) else 1000
                    bins_t6 = np.arange(0, max_size + coloc_bin_width, coloc_bin_width)
                    x_vals_t6 = np.linspace(0, max_size, 500) # strictly >= 0 prevents negative bleed!
                    
                    for i, grp in enumerate([f'Only {ch1_name}', f'Only {ch2_name}', 'Colocalized']):
                        grp_data = morph_df[morph_df['Group'] == grp]['Size'].dropna()
                        if len(grp_data) == 0: continue
                        
                        c = palette_colors[i]
                        
                        if globals().get('use_kde', False) and len(grp_data) > 1:
                            # 1. Smooth KDE Math (gaussian_kde natively calculates Density!)
                            x_line = x_vals_t6
                            y_line = gaussian_kde(grp_data)(x_vals_t6)
                        else:
                            # 2. Strict Polygon Math (Normalized manually to Density)
                            counts, edges = np.histogram(grp_data, bins=bins_t6)
                            area = counts.sum() * coloc_bin_width
                            density = counts / area if area > 0 else counts
                            centers = edges[:-1] + (coloc_bin_width / 2)
                            x_line = np.concatenate(([edges[0]], centers, [edges[-1]]))
                            y_line = np.concatenate(([0], density, [0]))
                        
                        if display_style in ["Histogram Only", "Both (Bar + Curve)"]:
                            ax2.hist(grp_data, bins=bins_t6, histtype='step', color=c, linewidth=line_width, density=True, label=f"{grp} (Bars)" if display_style == "Histogram Only" else None)
                            ax2.hist(grp_data, bins=bins_t6, histtype='stepfilled', color=c, alpha=0.2, linewidth=0, density=True)
                            
                        if display_style in ["Smooth Curve Only", "Both (Bar + Curve)"]:
                            ax2.plot(x_line, y_line, color=c, linestyle='-', linewidth=line_width, label=grp)
                            if display_style == "Smooth Curve Only":
                                ax2.fill_between(x_line, 0, y_line, color=c, alpha=0.1)

                        plot_central_marker(ax2, grp_data, c, "Mode")

                    ax2.set_title("Hydrodynamic Size Shift", color=axes_color, fontweight='bold', fontsize=title_size)
                    ax2.set_xlabel("Hydrodynamic Diameter (nm)", color=axes_color, fontsize=label_size)
                    ax2.set_ylabel("Density", color=axes_color, fontsize=label_size)
                    ax2.set_xlim(left=0)
                    ax2.set_ylim(bottom=0)
                                        
                    for ax in [ax1, ax2]:
                        ax.tick_params(colors=axes_color, labelsize=label_size, width=axes_width)
                        for spine in ax.spines.values(): 
                            spine.set_color(axes_color)
                            spine.set_linewidth(axes_width)
                        ax.set_facecolor(bg_color)
                        
                    if show_legend:
                        legend = ax2.legend(loc=legend_position, fontsize=leg_size)
                        if legend is not None:
                            plt.setp(legend.get_texts(), color=axes_color, fontsize=leg_size)
                            if legend.get_title():
                                plt.setp(legend.get_title(), color=axes_color, fontsize=leg_size, fontweight='bold')
                            legend.get_frame().set_facecolor(bg_color)
                            legend.get_frame().set_edgecolor(axes_color)
                            legend.get_frame().set_linewidth(axes_width)
                            
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    safe_filename = f"Coloc_Quality_{item['label'].replace(' ', '_')}"
                    create_download_buttons(fig, safe_filename)
                    plt.close(fig)

                    # --- Stoichiometry Statistics & Scoring ---
                    r_val = matched_df['C1_Intensity'].corr(matched_df['C2_Intensity'])
                    r_sq = r_val ** 2
                    
                    if r_val >= 0.7:
                        score, exp = "🟢 Strong (Good)", "A high score indicates proportional binding. For TetraSpeck beads, this proves the fluorophores are evenly distributed on the particles. In biological samples, this suggests target receptors are expressed at constant ratios."
                    elif r_val >= 0.4:
                        score, exp = "🟡 Moderate (Medium)", "A medium score suggests some proportional binding, but with significant variation. Beads might be photobleaching unevenly, or biological targets have variable expression."
                    else:
                        score, exp = "🔴 Weak (Bad)", "A low score means the intensities are independent. Binding is random. For TetraSpeck beads, this indicates severe degradation, photobleaching, or measurement noise."

                    st.markdown("### 📈 Stoichiometry Statistical Summary")
                    stat_cols = st.columns(3)
                    stat_cols[0].metric("Pearson Correlation (r)", round(r_val, 3))
                    stat_cols[1].metric("R-squared (R²)", round(r_sq, 3))
                    stat_cols[2].metric("Correlation Quality", score)
                    st.info(f"**Interpretation:** {exp}")

                    # --- FIXED: Upgraded Size Statistics to Stable Mode ---
                    st.markdown("### 🔬 Hydrodynamic Size Summary")

                    mode_size_c1 = calculate_stable_mode(morph_df[morph_df['Group'] == f'Only {ch1_name}']['Size'])
                    mode_size_c2 = calculate_stable_mode(morph_df[morph_df['Group'] == f'Only {ch2_name}']['Size'])
                    mode_size_coloc = calculate_stable_mode(morph_df[morph_df['Group'] == 'Colocalized']['Size'])
                    
                    avg_single_size = (mode_size_c1 + mode_size_c2) / 2
                    size_ratio = mode_size_coloc / avg_single_size if avg_single_size > 0 else 1
                    
                    if size_ratio >= 1.2:
                        size_score, size_exp = "🔴 Shift Detected", "Colocalized particles have a notably larger hydrodynamic diameter. The dual-labeling may be inducing aggregation, or the dyes are selectively binding to larger particles in the overall population."
                    else:
                        size_score, size_exp = "🟢 Consistent Size", "Dual-labeled particles share a nearly identical hydrodynamic size with single-labeled particles, confirming that dual-labeling does not severely alter their physical profile."

                    size_cols = st.columns(4)
                    size_cols[0].metric(f"{ch1_name} Mode Size", f"{round(mode_size_c1, 1)} nm")
                    size_cols[1].metric(f"{ch2_name} Mode Size", f"{round(mode_size_c2, 1)} nm")
                    size_cols[2].metric("Coloc. Mode Size", f"{round(mode_size_coloc, 1)} nm")
                    size_cols[3].metric("Size Status", size_score)
                    st.info(f"**Interpretation:** {size_exp}")
                    
                    # QC Data Export
                    qc_data = {
                        "Metric": [
                            "Pearson Correlation (r)", "R-squared (R²)", "Correlation Quality", "Correlation Interpretation",
                            f"{ch1_name} Mode Size (nm)", f"{ch2_name} Mode Size (nm)", "Colocalized Mode Size (nm)", "Size Status", "Size Interpretation"
                        ],
                        "Value": [
                            round(r_val, 3), round(r_sq, 3), score, exp,
                            round(mode_size_c1, 1), round(mode_size_c2, 1), round(mode_size_coloc, 1), size_score, size_exp
                        ]
                    }
                    
                    qc_csv = pd.DataFrame(qc_data).to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download QC Summary (CSV/Excel)",
                        data=qc_csv,
                        file_name=f"QC_Summary_{item['label'].replace(' ', '_')}.csv",
                        mime="text/csv"
                    )
                    st.markdown("---")
