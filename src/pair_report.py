"""Create a local orbit-pair report and export the trajectories used in its figures."""
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATE = ["x", "y", "z", "vx", "vy", "vz", "mass"] + [f"costate_{i}" for i in range(1, 8)]
COLUMNS = ["model", "stage", "candidate_row_index", "sample_id", "final_phase_deg", "time_TU", *STATE]


def trajectory(model, stage, candidate, sample_id, phase, tof, history):
    frame = pd.DataFrame(history, columns=STATE)
    frame["time_TU"] = np.linspace(0, tof, len(frame))
    frame["model"] = model
    frame["stage"] = stage
    frame["sample_id"] = sample_id
    frame["candidate_row_index"] = candidate
    frame["final_phase_deg"] = phase
    return frame[COLUMNS]


def report(run, results, paths, halos, departure, targets):
    data = pd.concat(paths, ignore_index=True) if paths else pd.DataFrame(columns=COLUMNS)
    data.to_csv(run / "trajectories.csv", index=False)
    results.to_csv(run / "shooting_check.csv", index=False)
    results.loc[results.verified].to_csv(run/"verified_solutions.csv",index=False)
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    colors = {"MLP": "#2868a0", "Diffusion": "#b94e24"}
    for i, (stage, title) in enumerate([("seed", "Predicted trajectories"), ("verified", "Verified after shooting")], 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        for halo in halos:
            ax.plot(*halo[:, :3].T, color="0.7", lw=0.8)
        ax.scatter(*departure[:3], color="black", s=18, label="Departure")
        ax.scatter(*targets[:, :3].T, color="crimson", marker="*", s=42, label="Arrival target")
        selected = data[data.stage == stage]
        for model, group in selected.groupby("model", sort=False):
            for j, (_, curve) in enumerate(group.groupby(["candidate_row_index","sample_id"])):
                ax.plot(*curve[["x","y","z"]].to_numpy().T, color=colors[model],
                        linestyle="--" if model == "Diffusion" else "-", label=model if j==0 else None)
        ax.set(title=title if len(selected) else title+" (no trajectories)", xlabel="x [LU]", ylabel="y [LU]", zlabel="z [LU]")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
    fig.savefig(run / "trajectories.png", dpi=165)
    plt.close(fig)
    cols = ["model", "sample_id", "final_phase", "verified", "optimizer_iterations", "optimized_TOF", "terminal_position_error_km"]
    table = results[cols].rename(columns=dict(final_phase="Arrival phase (deg)", verified="Verified",
        optimizer_iterations="Trial iterations", optimized_TOF="Refined TOF (TU)", terminal_position_error_km="Arrival miss (km)"))
    files = ["trajectories.csv", "shooting_check.csv", "features.csv", "mlp_predictions.csv",
             "diffusion_predictions.csv", "verified_solutions.csv", "trajectories.png", "orbit_pair.png"]
    links = " &nbsp; ".join(f'<a href="{f}">{f}</a>' for f in files if (run/f).exists())
    html = f"""<!doctype html><meta charset="utf-8"><title>Orbit pair results</title>
<style>body{{font:16px system-ui;max-width:1150px;margin:2rem auto;padding:0 1rem;color:#173048}}img{{width:100%}}td,th{{padding:.4rem .6rem;text-align:right}}table{{border-collapse:collapse}}tr{{border-bottom:1px solid #ccc}}a{{line-height:2}}</style>
<h1>Orbit pair results</h1><p>{escape(run.name)}</p><img src="trajectories.png" alt="Predicted and verified paths">
<h2>Shooting results</h2>{table.to_html(index=False,border=0,na_rep="—",float_format=lambda x:format(x,'.6g'))}
<h2>Data and figures</h2><p>{links}</p>"""
    (run/"index.html").write_text(html, encoding="utf-8")
    # Atomic replacement keeps the previous shortcut usable until the report is complete.
    tmp = run.parent / (run.name+".latest.tmp")
    url = run.name + "/index.html"
    tmp.write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}"><a href="{url}">Open latest orbit pair run</a>', encoding="utf-8")
    tmp.replace(run.parent/"latest.html")
