"""KidneyVision AI research workstation.  streamlit run dashboard/app.py"""
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pipeline import Segmenter, analyse, available, save_prediction  # noqa: E402
from preprocessing.common import path  # noqa: E402
from preprocessing.ingest import UnsuitableVolume, dicom_to_nifti, extract_zip  # noqa: E402
from reconstruction.mesh import NAMES, export, mask_to_mesh  # noqa: E402

st.set_page_config(page_title="KidneyVision AI (research)", layout="wide")
COL = {1: (200, 165, 140), 2: (240, 90, 40), 3: (60, 140, 240)}
HEX = {"kidney": "#c8a58c", "tumor": "#f05a28", "cyst": "#3c8cf0"}
BANNER = ("Research and education prototype. Not a medical device, not clinically validated, not a diagnosis. "
          "A negative result does not rule out kidney cancer.")


@st.cache_resource(show_spinner="Loading model")
def segmenter(name, backend, units):
    return Segmenter(name, backend, units)


@st.cache_data(show_spinner="Segmenting the CT volume", max_entries=3)
def run(scan, name, backend, units, threshold):
    return analyse(scan, segmenter(name, backend, units), threshold)


def demo_scans():
    return {p.name.split(".")[0]: str(p) for p in sorted(path("raw").glob("case_*.nii.gz"))}


def upload_to_nifti(up):
    work = Path(tempfile.gettempdir()) / "kidneyvision" / hashlib.sha1(up.getvalue()).hexdigest()[:16]
    work.mkdir(parents=True, exist_ok=True)
    name = up.name.lower()
    if name.endswith(".zip"):
        out = work / "series.nii.gz"
        if not out.exists():
            z = work / "upload.zip"
            z.write_bytes(up.getvalue())
            info = dicom_to_nifti(extract_zip(z, work / "dicom"), out)
            (work / "info.json").write_text(json.dumps(info))
        return str(out)
    suffix = ".nrrd" if name.endswith(".nrrd") else (".nii.gz" if name.endswith(".gz") else ".nii")
    f = work / f"upload{suffix}"
    f.write_bytes(up.getvalue())
    if suffix == ".nrrd":
        import SimpleITK as sitk
        sitk.WriteImage(sitk.ReadImage(str(f)), str(work / "upload.nii.gz"))
        return str(work / "upload.nii.gz")
    return str(f)


def reference_for(case):
    """Expert annotation in cache space, for public sample cases only."""
    f = path("cache") / case / "label.npy"
    return np.load(f) if f.exists() else None


def render(hu, lab, ref, unc, level, window, opacity, show, mode, aspect, cross, unc_on):
    lo = level - window / 2
    g = np.clip((hu - lo) / window * 255, 0, 255)
    rgb = np.repeat(g[..., None], 3, -1).astype(np.float32)
    layers = lab if mode != "Reference annotation" else ref
    for v, c in COL.items():
        if v not in show:
            continue
        m = layers == v
        rgb[m] = (1 - opacity) * rgb[m] + opacity * np.array(c)
        if mode == "Prediction with reference outline" and ref is not None:
            r = ref == v
            edge = r & ~(np.roll(r, 1, 0) & np.roll(r, -1, 0) & np.roll(r, 1, 1) & np.roll(r, -1, 1))
            rgb[edge] = (255, 255, 255) if v != 2 else (80, 255, 80)
    if unc_on:
        a = np.clip((unc - 0.15) / 0.5, 0, 1)[..., None] * 0.9
        rgb = rgb * (1 - a) + a * np.array((250, 220, 40))
    img = Image.fromarray(rgb.astype(np.uint8))
    h, w = hu.shape
    img = img.resize((w, int(round(h * aspect))), Image.NEAREST)
    fig = go.Figure(go.Image(z=np.asarray(img)))
    cx, cy = cross
    fig.add_shape(type="line", x0=cx, x1=cx, y0=0, y1=img.height - 1, line=dict(color="#39d0c0", width=1, dash="dot"))
    fig.add_shape(type="line", x0=0, x1=img.width - 1, y0=cy * aspect, y1=cy * aspect, line=dict(color="#39d0c0", width=1, dash="dot"))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=360, paper_bgcolor="#000", plot_bgcolor="#000",
                      dragmode="pan", uirevision="keep")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


@st.cache_data(show_spinner="Building surfaces", max_entries=8)
def surfaces(label, spacing):
    affine = np.diag([*spacing, 1.0])
    out = {}
    for v, n in NAMES.items():
        m = mask_to_mesh(label == v, affine)
        if m is not None:
            out[n] = m
    return out


def mesh_trace(mesh, color, name, opacity, shift=(0, 0, 0), clip=None):
    v = mesh.vertices + np.array(shift)   # (z, y, x) mm
    f = mesh.faces
    if clip is not None:
        axis, pos = clip
        f = f[mesh.vertices[f].mean(1)[:, axis] <= pos]
    if not len(f):
        return None
    return go.Mesh3d(x=v[:, 2], y=v[:, 1], z=v[:, 0], i=f[:, 0], j=f[:, 2], k=f[:, 1], color=color, opacity=opacity,
                     name=name, showlegend=True, flatshading=False,
                     lighting=dict(ambient=0.45, diffuse=0.8, specular=0.25, roughness=0.6))


def figure3d(traces, height):
    fig = go.Figure([t for t in traces if t is not None])
    axis = dict(backgroundcolor="#0b0f14", gridcolor="#1e2a36", color="#8aa0b4")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#0b0f14", uirevision="keep",
                      legend=dict(font=dict(color="#cdd9e5")),
                      scene=dict(aspectmode="data", xaxis=dict(title="x: patient right (mm)", **axis),
                                 yaxis=dict(title="y: anterior (mm)", **axis), zaxis=dict(title="z: superior (mm)", **axis)))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("KidneyVision AI")
st.sidebar.caption("Renal CT research workstation")
page = st.sidebar.radio("Workspace", ["Imaging", "3D tumor lab", "Evaluation", "Safety and data"])
st.warning(BANNER, icon="⚠️")

if page in ("Imaging", "3D tumor lab"):
    source = st.sidebar.radio("Input", ["Public KiTS23 test case", "Upload"])
    scan = case = None
    if source == "Upload":
        up = st.sidebar.file_uploader("NIfTI / NRRD volume, or a zipped DICOM series", type=["nii", "gz", "nrrd", "zip"])
        if up:
            try:
                scan = upload_to_nifti(up)
            except UnsuitableVolume as e:
                st.error(f"Input rejected: {e}")
                st.stop()
    else:
        demos = demo_scans()
        if demos:
            case = st.sidebar.selectbox("Sample (held-out patient)", list(demos))
            scan = demos[case]
    backend = st.sidebar.radio("Inference backend", ["coreml", "torch"], horizontal=True,
                               format_func={"coreml": "Core ML", "torch": "PyTorch MPS"}.get)
    models = available(backend)
    if not models:
        st.info("No trained model for this backend yet.")
        st.stop()
    default = models.index("unet3d") if "unet3d" in models else 0
    name = st.sidebar.selectbox("Model", models, index=default)
    units = st.sidebar.selectbox("Core ML compute units", ["ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"]) if backend == "coreml" else "ALL"
    use_thr = st.sidebar.checkbox("Custom tumor probability threshold", False)
    threshold = st.sidebar.slider("Tumor threshold", 0.05, 0.95, 0.5, 0.05) if use_thr else None
    patch = "256 × 256 slices" if name != "unet3d" else "48 × 96 × 96"
    st.sidebar.caption(f"Patch: {patch} (fixed by the trained model)")
    if st.sidebar.button("Analyse", type="primary", disabled=scan is None):
        st.session_state["request"] = (scan, name, backend, units, threshold, case)
    req = st.session_state.get("request")
    if not req:
        st.info("Choose a volume and a model, then press **Analyse**.")
        st.stop()
    try:
        res = run(*req[:5])
    except (UnsuitableVolume, ValueError, FileNotFoundError) as e:
        st.error(f"Analysis failed: {e}")
        st.stop()
    case = req[5]
    ref = reference_for(case) if case else None
    for w in res["qc"]["warnings"]:
        st.warning(w)

if page == "Imaging":
    hu, lab, unc = res["hu"], res["labels"], res["uncertainty"]
    sp = res["meta"]["spacing"]
    window = st.sidebar.slider("CT window width (HU)", 50, 2000, 400, 10)
    level = st.sidebar.slider("CT window level (HU)", -600, 600, 50, 10)
    opacity = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05)
    show = [v for v, n in NAMES.items() if st.sidebar.checkbox(n.title() + " overlay", True)]
    unc_on = st.sidebar.checkbox("Uncertainty overlay (yellow)", False)
    modes = ["Prediction"] + (["Prediction with reference outline", "Reference annotation"] if ref is not None else [])
    mode = st.sidebar.radio("Display", modes)
    main, side = st.columns([3, 1.15])
    with main:
        mass = np.argwhere(lab == 2)
        centre = [int(v) for v in (mass.mean(0) if len(mass) else np.array(lab.shape) / 2)]
        c1, c2, c3 = st.columns(3)
        key = f"{case}{res['model']}"
        z = c1.slider("Axial slice (z)", 0, lab.shape[0] - 1, centre[0], key="z" + key)
        y = c2.slider("Coronal slice (y)", 0, lab.shape[1] - 1, centre[1], key="y" + key)
        x = c3.slider("Sagittal slice (x)", 0, lab.shape[2] - 1, centre[2], key="x" + key)
        H, W = lab.shape[1], lab.shape[2]
        D = lab.shape[0]
        zasp = sp[0] / sp[2]

        def view(sl, flipud, fliplr, aspect, cross):
            def get(a):
                if a is None:
                    return None
                s = a[sl]
                s = s[::-1] if flipud else s
                return s[:, ::-1] if fliplr else s
            return render(get(hu), get(lab), get(ref), get(unc), level, window, opacity, show, mode, aspect, cross, unc_on)

        a, b = st.columns(2)
        a.caption("Axial (patient right on screen left)")
        a.plotly_chart(view((z, slice(None), slice(None)), True, True, 1.0, (W - 1 - x, H - 1 - y)), use_container_width=True)
        b.caption("Coronal")
        b.plotly_chart(view((slice(None), y, slice(None)), True, True, zasp, (W - 1 - x, D - 1 - z)), use_container_width=True)
        a, b = st.columns(2)
        a.caption("Sagittal (anterior on screen left)")
        a.plotly_chart(view((slice(None), slice(None), x), True, True, zasp, (H - 1 - y, D - 1 - z)), use_container_width=True)
        b.caption("3D reconstruction of predicted masks")
        meshes = surfaces(lab, sp)
        b.plotly_chart(figure3d([mesh_trace(m, HEX[n], n, 0.3 if n == "kidney" else 1.0) for n, m in meshes.items()], 360),
                       use_container_width=True)
    with side:
        m = res["measurements"]
        st.subheader("Research outputs")
        st.metric("Predicted tumor volume", f"{m['total_tumor_ml']:.1f} mL")
        st.metric("Predicted cyst volume", f"{m['total_cyst_ml']:.1f} mL")
        if ref is not None:
            ref_ml = float((ref == 2).sum() * np.prod(sp) / 1000)
            st.caption(f"Expert annotation tumor volume (resampled grid): {ref_ml:.1f} mL")
        if m["masses"]:
            st.dataframe(pd.DataFrame([{"component": c["id"], "kidney": c["kidney"], "mL": round(c["volume_ml"], 2),
                                        "max diam. mm": round(c["max_diameter_mm"], 1)} for c in m["masses"]]),
                         hide_index=True, use_container_width=True)
        else:
            st.write("No mass component of at least 0.1 mL was segmented. This does not rule out disease.")
        p = res["probs"]
        for v, n in NAMES.items():
            if (lab == v).any():
                st.caption(f"Mean {n} probability inside its mask: {float(p[v][lab == v].mean()):.2f} (uncalibrated)")
        st.caption("Pathology classification: not run on this workstation view. Segmentation cannot determine malignancy or stage.")
        st.divider()
        st.caption(f"Model: {res['model']}")
        st.caption(f"Preprocessing + inference: {res['inference_seconds']:.1f} s")
        q = res["qc"]
        st.caption(f"Scan {q['shape']} voxels · spacing {q['spacing_mm']} mm · orientation {q['orientation']}")
        if st.button("Prepare segmentation download"):
            out = Path(tempfile.gettempdir()) / "kidneyvision_seg.nii.gz"
            save_prediction(res, req[0], out)
            st.download_button("Download NIfTI (original grid)", out.read_bytes(), "prediction.nii.gz")

elif page == "3D tumor lab":
    lab, sp = res["labels"], res["meta"]["spacing"]
    st.subheader("Patient-specific surfaces from the segmentation (not generic anatomy)")
    pred = surfaces(lab, sp)
    if not pred:
        st.info("Nothing was segmented.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    k_op = c1.slider("Kidney opacity", 0.0, 1.0, 0.25, 0.05)
    m_op = c2.slider("Mass opacity", 0.1, 1.0, 1.0, 0.05)
    explode = c3.slider("Exploded view (mm)", 0, 80, 0, 5)
    shown = c1.multiselect("Structures", list(pred), default=list(pred))
    clip_axis = c2.selectbox("Clipping plane", ["none", "axial (z)", "coronal (y)", "sagittal (x)"])
    clip = None
    if clip_axis != "none":
        ax = ["axial (z)", "coronal (y)", "sagittal (x)"].index(clip_axis)
        allv = np.concatenate([m.vertices for m in pred.values()])
        clip = (ax, c3.slider("Plane position (mm)", float(allv[:, ax].min()), float(allv[:, ax].max()), float(allv[:, ax].max())))
    traces = []
    isolate = None
    if "tumor" in pred and "tumor" in shown:
        parts = sorted(pred["tumor"].split(only_watertight=False), key=lambda m: -abs(m.volume))
        if len(parts) > 1:
            pick = c1.selectbox("Isolate tumor component", ["all"] + [f"component {i + 1}" for i in range(len(parts))])
            if pick != "all":
                isolate = parts[int(pick.split()[-1]) - 1]
    offsets = {"kidney": (0, 0, 0), "tumor": (explode, 0, 0), "cyst": (-explode, 0, 0)}
    for n, m in pred.items():
        if n in shown:
            if n == "tumor" and isolate is not None:
                m = isolate
            traces.append(mesh_trace(m, HEX[n], f"predicted {n}", k_op if n == "kidney" else m_op, offsets[n], clip))
    case = req[5]
    ref = reference_for(case) if case else None
    if ref is not None and st.checkbox("Compare with the expert tumor surface (green)"):
        r = surfaces(ref, sp).get("tumor")
        if r is not None:
            traces.append(mesh_trace(r, "#40e070", "expert tumor", 0.4, offsets["tumor"], clip))
    if st.checkbox("Show uncertain boundary voxels (yellow)"):
        pts = np.argwhere((res["uncertainty"] > 0.5))
        if len(pts):
            pts = pts[:: max(1, len(pts) // 4000)] * np.array(sp)
            traces.append(go.Scatter3d(x=pts[:, 2], y=pts[:, 1], z=pts[:, 0], mode="markers", name="entropy > 0.5",
                                       marker=dict(size=1.8, color="#f4d428", opacity=0.6)))
    st.plotly_chart(figure3d(traces, 700), use_container_width=True)
    st.dataframe(pd.DataFrame(res["measurements"]["masses"]).drop(columns=["centroid_zyx", "bbox_zyx"], errors="ignore"),
                 hide_index=True, use_container_width=True)
    st.caption(f"Measurements are from the {res['measurements']['mask_source']}. They are not staging.")
    if st.button("Prepare mesh export (STL, OBJ, GLB)"):
        with tempfile.TemporaryDirectory() as d:
            from reconstruction.mesh import COLORS
            world = {}
            for n, m in pred.items():
                w = m.copy()
                w.vertices = w.vertices[:, ::-1]   # (z,y,x) -> (x,y,z) mm
                w.invert()
                w.visual.face_colors = COLORS[n]
                world[n] = w
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for f in export(world, d):
                    z.write(f, f.name)
        st.download_button("Download meshes.zip", buf.getvalue(), "meshes.zip")

elif page == "Evaluation":
    st.subheader("Saved experiment results (nothing here is typed in by hand)")
    exps = path("experiments")
    rows, hist = [], {}
    for d in sorted(exps.iterdir()):
        if not d.is_dir():
            continue
        if (d / "history.json").exists():
            hist[d.name] = json.loads((d / "history.json").read_text())
        f = d / "eval_test.json"
        if f.exists():
            e = json.loads(f.read_text())["summary"]
            r = e["regions"]
            l = e["lesion_detection"]
            rows.append({"model": d.name, "test patients": e["n_patients"],
                         **{f"{k} Dice": r[k]["dice"]["mean"] for k in ("kidney_and_masses", "masses", "tumor", "kidney", "cyst")},
                         "tumor IoU": r["tumor"]["iou"]["mean"], "tumor HD95 mm": r["tumor"]["hd95"]["mean"],
                         "lesion sensitivity": l["sensitivity"], "FP/scan": l["false_positives_per_scan"],
                         "tumor volume MAE mL": r["tumor"]["volume"]["mae_ml"]["mean"],
                         "params M": hist.get(d.name, {}).get("params", 0) / 1e6})
    if rows:
        df = pd.DataFrame(rows).set_index("model")
        st.dataframe(df.round(3), use_container_width=True)
        st.bar_chart(df[[c for c in df.columns if c.endswith("Dice")]], stack=False)
    else:
        st.info("No test evaluations saved yet.")
    if hist:
        pick = st.multiselect("Training curves", list(hist), default=list(hist)[:4])
        for title, get in (("Training loss", lambda h: h["train_loss"]), ("Validation tumor Dice", lambda h: h["val"]["tumor"]),
                           ("Validation kidney+masses Dice", lambda h: h["val"]["kidney_and_masses"]),
                           ("Validation cyst Dice", lambda h: h["val"]["cyst"])):
            fig = go.Figure([go.Scatter(x=[h["step"] for h in hist[n]["history"]], y=[get(h) for h in hist[n]["history"]], name=n)
                             for n in pick])
            fig.update_layout(title=title, height=280, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)
    if rows:
        sel = st.selectbox("Per-model detail", [r["model"] for r in rows])
        e = json.loads((exps / sel / "eval_test.json").read_text())
        s = e["summary"]
        st.json({k: {"dice": v["dice"], "empty_reference": v["empty_reference"]} for k, v in s["regions"].items()}, expanded=False)
        froc = s["lesion_detection"]["froc"]
        fig = go.Figure(go.Scatter(x=[p["fp_per_scan"] for p in froc], y=[p["sensitivity"] for p in froc],
                                   mode="lines+markers", text=[p["threshold"] for p in froc]))
        fig.update_layout(title="Free-response ROC (tumor lesions)", xaxis_title="false positives per scan",
                          yaxis_title="sensitivity", height=300)
        st.plotly_chart(fig, use_container_width=True)
        pts = [(c["regions"]["tumor"]["ref_ml"], c["regions"]["tumor"]["pred_ml"]) for c in e["cases"]]
        a = np.array(pts)
        fig = go.Figure(go.Scatter(x=a.mean(1), y=a[:, 1] - a[:, 0], mode="markers"))
        ba = s["regions"]["tumor"]["volume"]["bland_altman"]
        if ba:
            for v in [ba["bias_ml"], *ba["loa_ml"]]:
                fig.add_hline(y=v, line_dash="dash")
        fig.update_layout(title="Bland-Altman: tumor volume (predicted - reference)", xaxis_title="mean (mL)",
                          yaxis_title="difference (mL)", height=300)
        st.plotly_chart(fig, use_container_width=True)
        cal = exps / sel / "calibration.json"
        if cal.exists():
            c = json.loads(cal.read_text())
            fig = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], line_dash="dot", name="ideal")] + [
                go.Scatter(x=[p["confidence"] for p in c[k]["reliability"]], y=[p["accuracy"] for p in c[k]["reliability"]], name=k)
                for k in ("test_uncalibrated", "test_calibrated")])
            fig.update_layout(title=f"Reliability (temperature {c['temperature']:.2f}; ECE {c['test_uncalibrated']['ece']:.3f} → {c['test_calibrated']['ece']:.3f})", height=320)
            st.plotly_chart(fig, use_container_width=True)
    st.subheader("Core ML benchmark")
    for f in sorted(exps.glob("*/coreml_benchmark.json")):
        st.caption(f.parent.name)
        st.dataframe(pd.DataFrame(json.loads(f.read_text())).T, use_container_width=True)
    st.subheader("Benign vs malignant (pathology-confirmed labels)")
    for fname in ("radiomics.json", "cnn.json"):
        f = exps / "mass_classification" / fname
        if f.exists():
            m = json.loads(f.read_text())["models"]
            st.dataframe(pd.DataFrame([{"model": k, **{x: v["test"][x] for x in
                         ("n", "n_benign", "auroc", "auprc", "sensitivity", "specificity", "macro_f1", "ece")},
                         "AUROC 95% CI": str([round(a, 2) for a in v["test"]["auroc_ci95"]])} for k, v in m.items()]),
                         hide_index=True, use_container_width=True)
    st.caption("External validation: none yet. All numbers are from a local held-out KiTS23 subset, not the official challenge test set.")

else:
    doc = Path(__file__).resolve().parents[1] / "documentation"
    for f in ("SAFETY.md", "DATASETS.md", "LIMITATIONS.md"):
        if (doc / f).exists():
            st.markdown((doc / f).read_text())
