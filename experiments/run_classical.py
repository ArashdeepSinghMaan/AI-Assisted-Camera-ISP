"""Classical ISP experiments (README phases 1-4, 8, 10).

Usage:  python -m experiments.run_classical [section ...]
Writes results/classical/*.json and figures to results/figures/.
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from camera_isp.evaluation.metrics import delta_e2000, detection_scores, psnr, ssim
from camera_isp.io import metadata_reader as mr
from camera_isp.io.raw_reader import read_plain16
from camera_isp.isp import rgb_stages as rgb
from camera_isp.isp.demosaicing import METHODS as DEMOSAIC_METHODS, demosaic
from camera_isp.isp.raw_stages import (apply_lens_shading, black_level_correct, correct_defects,
                                       detect_defects, estimate_black_level)
from camera_isp.pipeline import ISPConfig, run_isp
from camera_isp.raw.bayer import mosaic, split_planes
from camera_isp.synthetic.sensor_sim import (CAM_FROM_SRGB, CCM_TRUE, COLORCHECKER_SRGB, SensorModel)
from experiments.common import (DATA, EVAL_SCENES, ISO_GAINS, RESULTS, SPEC, TRAIN_SCENES, flat_field_mean,
                                frame_ground_truth, frame_index, load_frame, load_scene, lsc_table,
                                noise_profile, save_json)
from experiments.detail_set import ILLUMS, capture

OUT = RESULTS / "classical"
FIG = RESULTS / "figures"


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(_u8(img), cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- Phase 1
def characterization():
    dark = read_plain16(DATA / "calib/dark/dark.plain16", SPEC)
    bl = estimate_black_level(dark)
    read_noise_dn = [float(np.std(p[np.abs(p - np.median(p)) < 10])) for p in split_planes(dark.astype(np.float64))]  # excludes hot/stuck pixels
    prof = noise_profile()
    m = SensorModel()
    span = SPEC.white_level - SPEC.black_level
    res = {
        "black_level_estimated_per_site": bl, "black_level_true": SPEC.black_level,
        "dark_frame_read_noise_dn": read_noise_dn,
        "noise_profile": {"a0": prof.a0, "b0": prof.b0, "b1": prof.b1},
        "derived": {
            "full_well_e_est": 1 / prof.a0, "full_well_e_true": m.full_well_e,
            "read_noise_e_est": float(np.sqrt(prof.b0) / prof.a0), "read_noise_e_true": m.read_noise_e,
            "adc_noise_dn_est": float(np.sqrt(prof.b1) * span), "adc_noise_dn_true": m.adc_noise_dn,
        },
        "snr_db_at_18pct_grey": {iso: float(20 * np.log10(0.18 / prof.sigma(np.array(0.18), g)))
                                 for iso, g in ISO_GAINS.items()},
    }
    save_json(res, OUT / "01_characterization.json")
    return res


# ---------------------------------------------------------------- Phase 2
def ingestion():
    rows, t_tot = [], 0
    for e in frame_index():
        t0 = time.perf_counter()
        raw = read_plain16(DATA / e["name"] / f"{e['name']}.plain16", SPEC)
        t_tot += time.perf_counter() - t0
        rows.append({"frame": e["name"], "shape": raw.shape, "dtype": str(raw.dtype),
                     "min": int(raw.min()), "max": int(raw.max())})
    bad = {}
    from camera_isp.io.raw_reader import RawValidationError, validate_raw
    for label, arr in {"wrong_shape": np.zeros((10, 10), np.uint16),
                       "wrong_dtype": np.zeros((SPEC.height, SPEC.width), np.float32),
                       "over_bit_depth": np.full((SPEC.height, SPEC.width), 2000, np.uint16)}.items():
        try:
            validate_raw(arr, SPEC); bad[label] = "accepted (BUG)"
        except RawValidationError as ex:
            bad[label] = f"rejected: {ex}"
    res = {"frames_validated": len(rows), "mean_read_ms": 1000 * t_tot / len(rows), "frames": rows,
           "negative_tests": bad}
    save_json(res, OUT / "02_ingestion.json")
    return res


# ---------------------------------------------------------------- 5.2-5.4 RAW stages
def raw_stages():
    prof = noise_profile()
    dpc = []
    for e in frame_index():
        raw, meta, wp, ccm, truth = load_frame(e["name"])
        x = black_level_correct(raw, SPEC.black_level, SPEC.white_level)
        hot = truth & (raw == SPEC.white_level)
        for label, ab in (("fixed_threshold", None), ("noise_aware", prof.ab(meta["analog_gain"]))):
            t0 = time.perf_counter(); m = detect_defects(x, noise_ab=ab); dt = time.perf_counter() - t0
            s = detection_scores(m, truth)
            s["hot_pixel_recall"] = float((m & hot).sum() / max(hot.sum(), 1))
            dpc.append({"frame": e["name"], "iso": e["iso"], "detector": label, "ms": 1000 * dt, **s})

    # Lens shading: residual non-uniformity on a held-out flat (flat_03 not
    # used? all 4 are averaged for calibration, so use a fresh simulated flat)
    from camera_isp.synthetic.sensor_sim import simulate_raw
    flat = np.full((SPEC.height, SPEC.width, 3), 0.75, np.float32)
    raw, _ = simulate_raw(flat, (0.55, 1.0, 0.62), SensorModel(), 1.0, np.random.default_rng(123))
    x = correct_defects(black_level_correct(raw, SPEC.black_level, SPEC.white_level))[0]

    def uniformity(img):
        p = split_planes(img)[0]  # G sites (GRBG: (0,0) is G)
        k = cv2.blur(p, (31, 31))
        hh, ww = k.shape
        corner = np.mean([k[40, 40], k[40, ww - 41], k[hh - 41, 40], k[hh - 41, ww - 41]])
        centre = k[hh // 2, ww // 2]
        rb = [cv2.blur(q, (31, 31)) for q in (split_planes(img)[1], split_planes(img)[2])]
        rgratio_c = rb[0][40, 40] / k[40, 40]; rgratio_m = rb[0][hh // 2, ww // 2] / centre
        return {"corner_to_centre_G": float(corner / centre),
                "std_over_mean_G": float(k.std() / k.mean()),
                "colour_shading_R_over_G_corner_vs_centre": float(rgratio_c / rgratio_m)}
    lsc = {"uncorrected": uniformity(x)}
    for method in ("grid17", "grid33", "radial"):
        lsc[method] = uniformity(apply_lens_shading(x, lsc_table(method)))
    sm = SensorModel().shading_map(SPEC.height, SPEC.width)
    true_gain = mosaic((1 / sm).astype(np.float32), SPEC.bayer_pattern)
    for method in ("grid17", "grid33", "radial"):
        g = apply_lens_shading(np.ones_like(x), lsc_table(method))
        err = np.abs(g / true_gain - 1)
        lsc[method]["gain_error_mean_pct"] = float(100 * err.mean())
        lsc[method]["gain_error_max_pct"] = float(100 * err.max())
    flat_vis = np.dstack([x[0::2, 0::2]] * 3)
    corr_vis = np.dstack([apply_lens_shading(x, lsc_table("radial"))[0::2, 0::2]] * 3)
    save_png(FIG / "lsc_flat_before_after.png",
             cv2.resize(np.hstack([flat_vis, corr_vis]) / 0.75 * 0.85, None, fx=0.25, fy=0.25,
                        interpolation=cv2.INTER_AREA))
    res = {"dead_pixel": dpc, "lens_shading": lsc}
    save_json(res, OUT / "03_raw_stages.json")
    return res


# ---------------------------------------------------------------- 5.5 demosaicing
def demosaicing():
    rows = []
    for scene, loader in EVAL_SCENES.items():
        gt = load_scene(loader)
        cfa = mosaic(gt, SPEC.bayer_pattern)
        for m in DEMOSAIC_METHODS:
            out = demosaic(cfa, SPEC.bayer_pattern, m)
            de = delta_e2000(out[8:-8, 8:-8], gt[8:-8, 8:-8])
            rows.append({"scene": scene, "method": m, "psnr": psnr(out, gt), "ssim": ssim(out, gt),
                         "deltaE2000_mean": float(de.mean())})
            if scene == "astronaut":
                save_png(FIG / f"demosaic_{m}.png", out[60:220, 200:360])
    save_png(FIG / "demosaic_gt.png", load_scene(EVAL_SCENES["astronaut"])[60:220, 200:360])
    # runtime at full IMX135 resolution
    raw, *_ = load_frame("frame_001")
    x = black_level_correct(raw, SPEC.black_level, SPEC.white_level)
    rt = {}
    for m in DEMOSAIC_METHODS:
        demosaic(x, SPEC.bayer_pattern, m)
        t0 = time.perf_counter()
        for _ in range(3):
            demosaic(x, SPEC.bayer_pattern, m)
        rt[m] = 1000 * (time.perf_counter() - t0) / 3
    res = {"protocol": "noise-free sRGB mosaic (GRBG) of native-resolution eval scenes; 8 px border excluded",
           "per_scene": rows, "runtime_ms_3264x2448": rt}
    save_json(res, OUT / "04_demosaicing.json")
    return res


# ---------------------------------------------------------------- 5.6 white balance
def white_balance():
    from camera_isp.synthetic.sensor_sim import simulate_raw
    errs = {m: [] for m in rgb.WB_METHODS}
    scenes = {**EVAL_SCENES, **TRAIN_SCENES}
    for s_i, (scene, loader) in enumerate(scenes.items()):
        srgb = load_scene(loader)
        h, w = srgb.shape[:2]
        model = SensorModel(); model.spec = type(model.spec)(width=w, height=h)
        for i_i, ill in enumerate(ILLUMS):
            raw, truth = simulate_raw(srgb, ill, model, 1.0, np.random.default_rng(100 * s_i + i_i), shading=False)
            x = correct_defects(black_level_correct(raw, 64, 1023))[0]
            img = demosaic(x, "GRBG", "malvar")
            for m, f in rgb.WB_METHODS.items():
                errs[m].append(rgb.angular_error_deg(f(img), truth["illuminant"]))
    summ = {m: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                "worst25_mean": float(np.mean(sorted(v)[-max(1, len(v) // 4):])), "max": float(np.max(v))}
            for m, v in errs.items()}
    res = {"protocol": f"{len(scenes)} scenes x {len(ILLUMS)} illuminants, ISO100, angular error (deg) of "
                       "estimated camera-RGB illuminant vs ground-truth .wp",
           "n": len(errs["gray_world"]), "summary": summ}
    save_json(res, OUT / "05_white_balance.json")
    return res


# ---------------------------------------------------------------- 5.7 colour correction
def color_correction():
    import json
    raw = read_plain16(DATA / "calib/chart/chart.plain16", SPEC)
    wp = mr.read_white_point(DATA / "calib/chart/chart.wp")
    rects = json.loads((DATA / "calib/chart/patches.json").read_text())
    base = ISPConfig(noise_profile=noise_profile(), lsc_table=lsc_table("radial"), denoise="none")
    target = COLORCHECKER_SRGB.astype(np.float32) / 255

    def patches(img):
        return np.array([img[y0 + 30:y1 - 30, x0 + 30:x1 - 30].reshape(-1, 3).mean(0) for y0, y1, x0, x1 in rects])

    def de(p):
        return delta_e2000(p[None], target[None])[0]

    out_no, _ = run_isp(raw, base, wp)
    # linear, white-balanced camera RGB patches for CCM fitting
    x = correct_defects(black_level_correct(raw, 64, 1023), noise_ab=noise_profile().ab(1.0))[0]
    x = apply_lens_shading(x, lsc_table("radial"))
    cam = rgb.apply_white_balance(demosaic(x, "GRBG", "malvar"), wp)
    src = patches(cam)
    dst = rgb.srgb_eotf(target)
    ccm_fit = rgb.fit_ccm(src, dst, white_preserving=True)
    # leave-one-out to avoid scoring the fit on its own training patches
    loo = []
    for i in range(24):
        keep = np.arange(24) != i
        M = rgb.fit_ccm(src[keep], dst[keep], True)
        loo.append(rgb.srgb_oetf((src[i:i + 1] @ M.T))[0])
    loo = np.array(loo)
    res = {}
    for label, ccm in (("no_ccm", None), ("metadata_ccm", CCM_TRUE), ("chart_fitted_ccm", ccm_fit)):
        cfg = ISPConfig(**{**base.__dict__, "ccm": ccm})
        out, _ = run_isp(raw, cfg, wp)
        d = de(patches(out))
        res[label] = {"deltaE2000_mean": float(d.mean()), "deltaE2000_max": float(d.max()),
                      "deltaE2000_neutral_mean": float(d[18:].mean()),
                      "deltaE2000_chromatic_mean": float(d[:18].mean())}
        save_png(FIG / f"chart_{label}.png", cv2.resize(out, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA))
    d_in = de(rgb.srgb_oetf(src @ ccm_fit.T))
    res["patch_level_fit_in_sample"] = {"deltaE2000_mean": float(d_in.mean()), "deltaE2000_max": float(d_in.max())}
    d = de(loo)
    res["patch_level_fit_leave_one_out"] = {"deltaE2000_mean": float(d.mean()), "deltaE2000_max": float(d.max())}
    res["ccm_fit_vs_true_frobenius"] = float(np.linalg.norm(ccm_fit - CCM_TRUE))
    res["ccm_fitted"] = ccm_fit
    res["ccm_true"] = CCM_TRUE
    save_json(res, OUT / "06_color_correction.json")
    return res


# ---------------------------------------------------------------- 5.8 + 7 denoising / adaptive ISP
NLM_H = [0, 2, 4, 6, 8, 11, 14, 18, 23, 29]


def _nlm(img, h):
    return img if h == 0 else rgb.denoise_nlm_ycc(img, h_luma=h, h_chroma=1.6 * h)


def fit_adaptive_rule():
    """Grid-search best NLM h per gain on TRAINING scenes, fit h = c1*sqrt(g) + c0."""
    best = {}
    for iso, g in ISO_GAINS.items():
        scores = np.zeros(len(NLM_H))
        for k, (scene, loader) in enumerate(TRAIN_SCENES.items()):
            gt = load_scene(loader)
            if max(gt.shape[:2]) > 800:
                gt = gt[:600, :800]
            noisy = capture(gt, g, ILLUMS[k % 6], seed=k)
            scores += [psnr(_nlm(noisy, h), gt) for h in NLM_H]
        best[iso] = NLM_H[int(np.argmax(scores))]
    sg = np.sqrt(list(ISO_GAINS.values()))
    c1, c0 = np.polyfit(sg, list(best.values()), 1)
    res = {"best_h_per_iso_train": best, "rule": {"c1": float(c1), "c0": float(c0)}}
    save_json(res, OUT / "07a_adaptive_rule_fit.json")
    return res


def denoising(rule):
    c1, c0 = rule["rule"]["c1"], rule["rule"]["c0"]
    rows = []
    cache = {}
    for iso, g in ISO_GAINS.items():
        for k, (scene, loader) in enumerate(EVAL_SCENES.items()):
            gt = load_scene(loader)
            noisy = capture(gt, g, ILLUMS[(k + 2) % 6], seed=1000 + k)
            cache[(iso, scene)] = noisy
            h_ad = float(np.clip(c1 * np.sqrt(g) + c0, 0, 30))
            cand = {
                "none": lambda: noisy,
                "gaussian_s1": lambda: rgb.denoise_gaussian(noisy, 1.0),
                "bilateral": lambda: rgb.denoise_bilateral(noisy),
                "chroma_only": lambda: rgb.denoise_chroma_only(noisy),
                "nlm_fixed_h6": lambda: _nlm(noisy, 6),
                "nlm_adaptive": lambda: _nlm(noisy, h_ad),
            }
            for m, f in cand.items():
                t0 = time.perf_counter(); out = f(); dt = time.perf_counter() - t0
                rows.append({"iso": iso, "scene": scene, "method": m, "psnr": psnr(out, gt), "ssim": ssim(out, gt),
                             "ms": 1000 * dt, "h": h_ad if m == "nlm_adaptive" else None})
                if scene == "chelsea" and iso == 1600:
                    save_png(FIG / f"denoise_iso1600_{m}.png", out[60:220, 140:300])
            # oracle: best h for this very image (upper bound for any h rule)
            best = max(psnr(_nlm(noisy, h), gt) for h in NLM_H)
            rows.append({"iso": iso, "scene": scene, "method": "nlm_oracle_h", "psnr": best})
        save_png(FIG / "denoise_gt.png", load_scene(EVAL_SCENES["chelsea"])[60:220, 140:300])
    np.savez_compressed(OUT / "noisy_eval_captures.npz",
                        **{f"{s}_{iso}": v.astype(np.float16) for (iso, s), v in cache.items()})
    save_json({"protocol": "native-res eval scenes, full sensor model, ISP front end (BLC, noise-aware DPC, "
                           "Malvar, metadata WB, CCM, sRGB gamma); denoiser applied to display RGB",
               "rows": rows}, OUT / "07b_denoising.json")
    return rows


# ---------------------------------------------------------------- 5.9 tone mapping / clipping
def tone_mapping():
    rows = []
    for scene, loader in EVAL_SCENES.items():
        lin = rgb.srgb_eotf(load_scene(loader))
        for stops in (0, 1, 2, 3):
            hdr = lin * 2 ** stops
            for m, f in (("clip", lambda x: np.clip(x, 0, 1)), ("reinhard", rgb.tone_map_reinhard),
                         ("filmic", rgb.tone_map_filmic)):
                out = f(hdr)
                disp = rgb.srgb_oetf(out)
                clipped = float((out.max(-1) >= 0.999).mean() * 100)
                rows.append({"scene": scene, "overexposure_stops": stops, "method": m, "clipped_pct": clipped,
                             "mean_display_luma": float(rgb.luminance(disp).mean()),
                             "ssim_vs_reference_exposure": ssim(disp, load_scene(loader))})
                if scene == "coffee" and stops == 2:
                    save_png(FIG / f"tonemap_+2EV_{m}.png", cv2.resize(disp, None, fx=0.5, fy=0.5))
    save_json({"rows": rows}, OUT / "08_tone_mapping.json")
    return rows


# ---------------------------------------------------------------- 5.11 sharpening
def sharpening():
    rows = []
    for scene, loader in EVAL_SCENES.items():
        gt = load_scene(loader)
        noisy = capture(gt, 1.0, ILLUMS[0], seed=7)
        base = _nlm(noisy, 4)
        ge_gt = float(np.mean(np.abs(cv2.Laplacian(rgb.luminance(gt), cv2.CV_32F))))
        for a in (0.0, 0.3, 0.6, 1.0):
            out = rgb.sharpen_unsharp_luma(base, a) if a else base
            ge = float(np.mean(np.abs(cv2.Laplacian(rgb.luminance(out), cv2.CV_32F))))
            rows.append({"scene": scene, "amount": a, "psnr": psnr(out, gt), "ssim": ssim(out, gt),
                         "laplacian_energy_ratio_vs_gt": ge / ge_gt})
    save_json({"rows": rows}, OUT / "09_sharpening.json")
    return rows


# ---------------------------------------------------------------- full pipeline + ablation
def full_pipeline(rule):
    import camera_isp.pipeline as P
    c1, c0 = rule["rule"]["c1"], rule["rule"]["c0"]
    P.adaptive_denoise_strength = lambda g: float(np.clip(c1 * np.sqrt(g) + c0, 0, 30))
    prof = noise_profile()
    full = ISPConfig(noise_profile=prof, lsc_table=lsc_table("radial"), demosaic="malvar", denoise="adaptive")
    rows, timings = [], []
    for e in frame_index():
        raw, meta, wp, ccm, _ = load_frame(e["name"])
        gt = frame_ground_truth(e["scene"])
        cfg = ISPConfig(**{**full.__dict__, "ccm": ccm})
        out, t = run_isp(raw, cfg, wp, meta)
        timings.append(t)
        de = delta_e2000(out[::4, ::4], gt[::4, ::4])
        rows.append({"frame": e["name"], "scene": e["scene"], "iso": e["iso"], "illuminant": e["illuminant"],
                     "psnr": psnr(out, gt), "ssim": ssim(out[::2, ::2], gt[::2, ::2]),
                     "deltaE2000_mean": float(de.mean()), "total_ms": sum(t.values())})
        save_png(FIG / f"pipeline_{e['name']}_iso{e['iso']}.png",
                 cv2.resize(out, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
        print("  ", rows[-1], flush=True)
    stage_ms = {k: float(np.mean([t.get(k, 0) for t in timings])) for k in timings[0]}

    # ablation on frame_001 (ISO100, astronaut) and frame_003 (ISO1600)
    abl = []
    for name in ("frame_001", "frame_003"):
        raw, meta, wp, ccm, _ = load_frame(name)
        gt = frame_ground_truth(meta["scene"])
        full_c = ISPConfig(**{**full.__dict__, "ccm": ccm})
        variants = {
            "full_pipeline": full_c,
            "no_dead_pixel_correction": ISPConfig(**{**full_c.__dict__, "dpc": False}),
            "no_lens_shading_correction": ISPConfig(**{**full_c.__dict__, "lsc_table": None}),
            "bilinear_demosaic": ISPConfig(**{**full_c.__dict__, "demosaic": "bilinear"}),
            "gray_world_wb_instead_of_metadata": ISPConfig(**{**full_c.__dict__, "wb": "gray_world"}),
            "no_color_correction": ISPConfig(**{**full_c.__dict__, "ccm": None}),
            "no_denoise": ISPConfig(**{**full_c.__dict__, "denoise": "none"}),
        }
        for label, cfg in variants.items():
            out, _ = run_isp(raw, cfg, wp, meta)
            de = delta_e2000(out[::4, ::4], gt[::4, ::4])
            abl.append({"frame": name, "iso": meta["iso"], "variant": label, "psnr": psnr(out, gt),
                        "deltaE2000_mean": float(de.mean())})
            if name == "frame_001":
                save_png(FIG / f"ablation_{label}.png", out[100:600, 1500:2100])
        print("  ablation", name, flush=True)
    save_png(FIG / "ablation_gt.png", frame_ground_truth("astronaut")[100:600, 1500:2100])
    res = {"config": "BLC -> noise-aware DPC -> radial LSC -> Malvar -> metadata WB -> metadata CCM -> sRGB -> "
                     "adaptive NLM (YCbCr)", "frames": rows, "mean_stage_ms_3264x2448": stage_ms, "ablation": abl}
    save_json(res, OUT / "10_full_pipeline.json")
    return res


SECTIONS = ["characterization", "ingestion", "raw_stages", "demosaicing", "white_balance", "color_correction",
            "denoise", "tone_mapping", "sharpening", "full_pipeline"]

if __name__ == "__main__":
    wanted = sys.argv[1:] or SECTIONS
    rule = None
    for s in wanted:
        t0 = time.time()
        print(f"== {s}", flush=True)
        if s in ("denoise", "full_pipeline"):
            import json
            p = OUT / "07a_adaptive_rule_fit.json"
            rule = rule or (json.loads(p.read_text()) if p.exists() else fit_adaptive_rule())
            if s == "denoise":
                denoising(rule)
            else:
                full_pipeline(rule)
        else:
            globals()[s]()
        print(f"   done in {time.time() - t0:.1f}s", flush=True)
