#!/usr/bin/env python3
"""Build a portable, offline training explorer from a single TensorBoard run."""
import argparse
import json
import math
from pathlib import Path

TAGS = {
    "reward": "rollout/ep_rew_mean",
    "length": "rollout/ep_len_mean",
    "entropy": "train/entropy_loss",
    "variance": "train/explained_variance",
}
REPORT = Path(__file__).parent / "docs" / "index.html"


def extract(events):
    """Export only whitelisted scalars, no workstation or wall-clock metadata."""
    available = set(events.Tags()["scalars"])
    series = {}
    for metric, tag in TAGS.items():
        if tag in available:
            points = {
                event.step: round(event.value, 6)
                for event in events.Scalars(tag) if math.isfinite(event.value)
            }
            if points:
                series[metric] = sorted(points.items())
    if len(series.get("reward", [])) < 2:
        raise ValueError("Choose a run with at least two finite rollout/ep_rew_mean values.")
    return series


def render(series):
    # The checked-in example doubles as the template. Its evaluation belongs to one run.
    template = REPORT.read_text(encoding="utf-8")
    marker = '<script id="scalars" type="application/json">'
    before, data = template.split(marker, 1)
    reference, after = data.split("</script>", 1)
    payload = json.dumps(series, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    if payload != reference and '<section class="evidence"' in before:
        prefix, section = before.split('<section class="evidence"', 1)
        before = prefix + section.split("</section>", 1)[1].lstrip()
    return before + marker + payload + "</script>" + after


def preview(points):
    """Compact reward chart for the GitHub README using each bin's extrema."""
    steps, values = zip(*points)
    top = max(values)
    floor = min(0, min(values))
    span = max(top - floor, 1)
    stride = max(len(points) // 500, 1)
    trace = []
    for i in range(0, len(points), stride):
        batch = points[i:i + stride]
        for step, value in sorted({min(batch, key=lambda p: p[1]), max(batch, key=lambda p: p[1])}):
            x = 50 + (step - steps[0]) * 900 / (steps[-1] - steps[0])
            trace.append(f"{x:.1f},{294 - (value - floor) / span * 158:.1f}")
    line = " ".join(trace)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 350" role="img">
  <title>PPO training reward over {steps[-1]:,} steps</title>
  <defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#57e3b9" stop-opacity=".3"/><stop offset="1" stop-color="#57e3b9" stop-opacity="0"/></linearGradient></defs>
  <rect width="1000" height="350" rx="22" fill="#0d171e"/>
  <g font-family="monospace" font-size="15" fill="#b3c6d2">
    <text x="50" y="48" fill="#57e3b9">PPO  /  TRAINING REWARD</text>
    <text x="950" y="48" text-anchor="end">{len(points):,} samples</text>
    <text x="50" y="98" font-size="32" font-weight="bold" font-family="sans-serif" fill="white">{values[-1]:,.2f} final</text>
    <text x="950" y="98" text-anchor="end" fill="#ffcb8a">{top:,.2f} peak</text>
    <path stroke="#2a3c46" d="M50 136h900 M50 215h900 M50 294h900"/>
    <polygon points="50,294 {line} 950,294" fill="url(#fill)"/>
    <polyline points="{line}" fill="none" stroke="#57e3b9" stroke-width="2" stroke-linejoin="round"/>
    <text x="50" y="324">{steps[0]:,}</text>
    <text x="950" y="324" text-anchor="end">{steps[-1]:,} steps</text>
  </g>
</svg>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One run directory, e.g. logs/PPO_1")
    parser.add_argument("--output", type=Path, default=Path("reports/training.html"))
    parser.add_argument("--preview", type=Path, help="Optional .svg for a README")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or (args.preview and args.preview.suffix.lower() != ".svg"):
        parser.error("Use .html for the report and .svg for the preview.")
    if not args.run.is_dir():
        parser.error(f"Missing TensorBoard directory {args.run}")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    try:
        series = extract(EventAccumulator(str(args.run), size_guidance={"scalars": 0}).Reload())
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(series), encoding="utf-8", newline="\n")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        args.preview.write_text(preview(series["reward"]), encoding="utf-8", newline="\n")
    print(f"Wrote {args.output} with {len(series['reward']):,} reward samples.")


if __name__ == "__main__":
    main()
