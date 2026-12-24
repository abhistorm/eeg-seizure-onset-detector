"""End-to-end experiment: generate, featurise, train, evaluate, plot.

Run with:  python -m eeg_seizure
Writes results.json and docs/images/*.png, and prints a summary table.
All data is synthetic; numbers describe performance on the simulator,
not on patients.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .evaluate import event_metrics, roc_auc, window_metrics
from .features import FEATURE_NAMES, extract_dataset
from .model import MLP, BandPowerThresholdBaseline, StandardScaler, gradient_check
from .synth import CHANNEL_NAMES, generate_cohort, patient_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _split_recordings(recordings, split):
    by_patient: dict[int, list] = {}
    for rec in recordings:
        by_patient.setdefault(rec.patient_id, []).append(rec)
    return {name: [r for pid in ids for r in by_patient[pid]]
            for name, ids in split.items()}


def _per_recording(rec_idx, starts, pred, n_rec):
    return [(starts[rec_idx == i], pred[rec_idx == i]) for i in range(n_rec)]


def _evaluate_detector(name, recordings, starts, rec_idx, y, scores, pred):
    wm = window_metrics(y, pred)
    em = event_metrics(recordings, _per_recording(rec_idx, starts, pred, len(recordings)))
    return {
        "detector": name,
        "window_auc": roc_auc(y, scores),
        **{f"window_{k}": v for k, v in wm.items()},
        **em,
    }


def run_experiment(seed: int = 7, make_plots: bool = True, verbose: bool = True) -> dict:
    recordings = generate_cohort(n_patients=24, recordings_per_patient=2,
                                 duration_s=300.0, seed=seed)
    split = patient_split(24, seed=11)
    parts = _split_recordings(recordings, split)
    data = {name: extract_dataset(recs) for name, recs in parts.items()}
    Xtr, ytr, _, _ = data["train"]
    Xva, yva, _, _ = data["val"]
    Xte, yte, starts_te, rec_te = data["test"]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    # Verify backprop numerically before trusting training.
    probe = MLP(Xtr.shape[1], hidden=(16, 8), seed=1)
    grad_err = gradient_check(probe, Xtr_s[:64], ytr[:64])

    model = MLP(Xtr.shape[1], hidden=(64, 32), seed=3)
    history = model.fit(Xtr_s, ytr, epochs=60, verbose=verbose)

    # Operating threshold chosen on validation windows (max F1), then frozen.
    val_scores = model.predict_proba(Xva_s)
    thresholds = np.linspace(0.05, 0.95, 91)
    f1s = [window_metrics(yva, (val_scores >= t).astype(int))["f1"] for t in thresholds]
    threshold = float(thresholds[int(np.argmax(f1s))])

    test_scores = model.predict_proba(Xte_s)
    test_pred = (test_scores >= threshold).astype(int)
    mlp_results = _evaluate_detector("MLP (from scratch)", parts["test"],
                                     starts_te, rec_te, yte, test_scores, test_pred)

    power_idx = FEATURE_NAMES.index("mean_log_total_power")
    baseline = BandPowerThresholdBaseline(power_idx).fit(Xtr, ytr)
    base_scores = baseline.score(Xte)
    base_pred = baseline.predict(Xte)
    base_results = _evaluate_detector("Band-power threshold", parts["test"],
                                      starts_te, rec_te, yte, base_scores, base_pred)

    # Robustness: same held-out patients' parameter family is not reused;
    # instead a fresh cohort under heavier muscle artefact + sensor noise.
    shifted = generate_cohort(n_patients=8, recordings_per_patient=2,
                              duration_s=300.0, seed=99, muscle_rate_scale=3.0,
                              extra_noise_uv=6.0, patient_id_offset=1000)
    Xsh, ysh, starts_sh, rec_sh = extract_dataset(shifted)
    sh_scores = model.predict_proba(scaler.transform(Xsh))
    sh_pred = (sh_scores >= threshold).astype(int)
    robust_mlp = _evaluate_detector("MLP under artefact/noise shift", shifted,
                                    starts_sh, rec_sh, ysh, sh_scores, sh_pred)
    robust_base = _evaluate_detector(
        "Band-power under shift", shifted, starts_sh, rec_sh, ysh,
        baseline.score(Xsh), baseline.predict(Xsh))

    results = {
        "data": "synthetic (simulator in eeg_seizure/synth.py); no patient data",
        "seed": seed,
        "patients": {"train": split["train"], "val": split["val"], "test": split["test"]},
        "windows": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)),
                    "test_ictal_fraction": float(yte.mean())},
        "gradient_check_max_rel_error": grad_err,
        "mlp_threshold_from_val": threshold,
        "baseline_power_threshold": baseline.threshold_,
        "train_loss_first": history[0],
        "train_loss_last": history[-1],
        "test_mlp": mlp_results,
        "test_baseline": base_results,
        "robustness_mlp": robust_mlp,
        "robustness_baseline": robust_base,
    }

    if make_plots:
        _make_plots(parts["test"][0], yte, test_scores, starts_te, rec_te,
                    mlp_results, base_results, history)
    with open(os.path.join(ROOT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    if verbose:
        _print_summary(results)
    return results


def _print_summary(r: dict) -> None:
    print("\n=== Synthetic EEG seizure onset detection (patient-disjoint test) ===")
    print(f"gradient check max rel. error: {r['gradient_check_max_rel_error']:.2e}")
    for key in ("test_mlp", "test_baseline", "robustness_mlp", "robustness_baseline"):
        d = r[key]
        lat = d["median_latency_s"]
        print(f"{d['detector']:38s} AUC {d['window_auc']:.3f}  F1 {d['window_f1']:.3f}  "
              f"sens {d['detected']}/{d['n_seizures']} ({d['sensitivity']:.2f})  "
              f"FA/h {d['false_alarms_per_hour']:.2f}  "
              f"median latency {lat if lat is None else round(lat, 1)} s")


def _make_plots(example_rec, yte, test_scores, starts_te, rec_te,
                mlp_results, base_results, history) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = os.path.join(ROOT, "docs", "images")
    os.makedirs(out, exist_ok=True)

    # 1. Example recording with seizure shading + detector probability.
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    t = np.arange(example_rec.signal.shape[1]) / example_rec.fs
    step = 4  # downsample for plotting only
    for ch in range(example_rec.signal.shape[0]):
        axes[0].plot(t[::step], example_rec.signal[ch, ::step] + ch * 220,
                     lw=0.5, label=CHANNEL_NAMES[ch])
    for sz in example_rec.seizures:
        axes[0].axvspan(sz.onset_s, sz.offset_s, color="red", alpha=0.12)
        axes[1].axvspan(sz.onset_s, sz.offset_s, color="red", alpha=0.12)
    axes[0].set_yticks([ch * 220 for ch in range(len(CHANNEL_NAMES))])
    axes[0].set_yticklabels(CHANNEL_NAMES)
    axes[0].set_ylabel("channel (offset, uV)")
    axes[0].set_title("Synthetic 8-channel EEG, held-out patient (red = simulated seizure)")
    axes[0].legend(ncol=8, fontsize=7, loc="upper right")
    mask = rec_te == 0
    axes[1].plot(starts_te[mask], test_scores[mask], color="darkred", lw=1.2)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("P(ictal)")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_recording.png"), dpi=140)
    plt.close(fig)

    # 2. ROC curves from test window scores (MLP) + baseline operating point.
    order = np.argsort(-test_scores)
    y_sorted = yte[order]
    tpr = np.cumsum(y_sorted) / max(yte.sum(), 1)
    fpr = np.cumsum(1 - y_sorted) / max(len(yte) - yte.sum(), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color="darkred",
            label=f"MLP (AUC {mlp_results['window_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    base_fpr = base_results["window_fp"] / max(
        base_results["window_fp"] + base_results["window_tn"], 1)
    ax.scatter([base_fpr], [base_results["window_recall"]], s=70, color="navy",
               label=f"Band-power threshold (AUC {base_results['window_auc']:.3f})")
    ax.set_xlabel("false positive rate (windows)")
    ax.set_ylabel("true positive rate (windows)")
    ax.set_title("Window-level ROC, patient-disjoint test set (synthetic)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "roc_curve.png"), dpi=140)
    plt.close(fig)

    # 3. Event metrics comparison + training loss.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = ["MLP", "Band-power"]
    sens = [mlp_results["sensitivity"], base_results["sensitivity"]]
    fah = [mlp_results["false_alarms_per_hour"], base_results["false_alarms_per_hour"]]
    axes[0].bar(labels, sens, color=["darkred", "navy"])
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("event sensitivity")
    axes[0].set_title("Seizures detected")
    axes[1].bar(labels, fah, color=["darkred", "navy"])
    axes[1].set_ylabel("false alarms / hour")
    axes[1].set_title("False alarm rate")
    axes[2].plot(history, color="darkred")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("weighted BCE loss")
    axes[2].set_title("MLP training loss")
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "event_metrics.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run_experiment()
