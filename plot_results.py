"""Render the README benchmark figure from committed fold reports (stdlib only)."""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DARK = "#132843"
MID = "#465e79"


def load(file, model):
    return json.loads((ROOT / "results" / (file + ".json")).read_text())["pooled"][
        model
    ]


def draw():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="546" viewBox="0 0 1160 546" font-family="DejaVu Sans, sans-serif" role="img">',
        f"<title>{escape(TITLE)}</title>",
    ]

    def label(x, y, s, size=18, color=DARK, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}" font-size="{size}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, fill, rx=0, opacity=1):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" opacity="{opacity}"/>'
        )

    rect(0, 0, 1160, 546, "#f6f8fc", 18)
    rect(32, 29, 6, 56, ACCENT, 3)
    label(56, 45, TITLE, 16, ACCENT, 700)
    label(55, 82, SUBTITLE, 29, DARK, 700)
    label(1120, 45, DATA, 17, MID, 500, "end")
    label(1120, 81, SPLIT, 19, DARK, 700, "end")
    rect(34, 108, 1092, 1, "#ced8e5")
    label(36, 149, METRIC.replace("_", " ").title() + "  /  %", 20, DARK, 700)
    label(738, 149, "Predictions by true class", 20, DARK, 700)
    step = 264 / len(ROWS)
    for i, (name, file, model) in enumerate(ROWS):
        y = 183 + step * (i + 0.5)
        value = load(file, model)[METRIC]
        label(36, y + 6, name, 17, DARK, 700 if i == HIGHLIGHT else 400)
        rect(298, y - 9, 275, 18, "#e0e7f0", 5)
        rect(
            298,
            y - 9,
            round(value * 275, 2),
            18,
            ACCENT if i == HIGHLIGHT else "#91a8c5",
            5,
        )
        label(
            655,
            y + 6,
            f"{value:.2%}",
            18,
            ACCENT if i == HIGHLIGHT else DARK,
            700,
            "end",
        )
    rect(695, 139, 1, 305, "#d5deeb")
    cm = load(*ROWS[HIGHLIGHT][1:])["confusion"]
    width = 300 / len(cm)
    height = 237 / len(cm)
    for i, row in enumerate(cm):
        y = 202 + i * height
        label(810, y + height / 2 + 5, LABELS[i], 15, MID, 500, "end")
        for j, count in enumerate(row):
            x = 820 + j * width
            if i == 0:
                label(x + width / 2, 189, LABELS[j], 15, MID, 500, "middle")
            frac = count / max(sum(row), 1)
            rect(
                x + 1,
                y + 1,
                width - 3,
                height - 3,
                ACCENT,
                5,
                round(0.06 + 0.94 * frac, 3),
            )
            label(
                x + width / 2,
                y + height / 2 + 5,
                f"{count:,}",
                15 if count > 999 else 16,
                "white" if frac >= 0.55 else DARK,
                700 if i == j else 400,
                "middle",
            )
    label(36, 477, NOTE, 16, MID, 400)
    label(
        36,
        510,
        "Matrix  /  "
        + ROWS[HIGHLIGHT][0]
        + "     ·     Rows are targets, columns are predictions. Cells show counts shaded by row fraction.",
        15,
        MID,
    )
    out.append("</svg>")
    (ROOT / "docs" / "benchmark.svg").write_text("\n".join(out) + "\n")


TITLE = "EMOEEG-MC    /    THREE VALENCE CLASSES"
SUBTITLE = "Session calibration improves cross-person recall"
DATA = "1,134 trials    ·    54 participants"
SPLIT = "Six participant folds"
METRIC = "balanced_accuracy"
ACCENT = "#6049a9"
LABELS = ["Negative", "Neutral", "Positive"]
ROWS = [
    ("Majority class", "benchmark", "majority"),
    ("Trial z-score · SVM", "benchmark", "trial_z"),
    ("Band Transformer", "compact", "compact"),
    ("125-token ViT", "token_cv", "token_session"),
    ("Kernel ridge", "kernel", "kernel"),
    ("Session z-score · SVM", "benchmark", "session_z"),
]
HIGHLIGHT = 5
NOTE = "Balanced accuracy gives each class equal weight. Session calibration uses all unlabeled trials from the same person."


def ablation():
    rows = [
        ("legacy", "Original pooling"),
        ("pool", "Corrected pooling"),
        ("positions", "+ positions"),
        ("calibrated", "+ session scale"),
        ("token_trial", "Tokens · trial scale"),
        ("token_session", "Tokens · session"),
    ]
    colors = ["#534498", "#d08636", "#14877a"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="516" viewBox="0 0 1160 516" font-family="DejaVu Sans, sans-serif" role="img">',
        "<title>Prediction counts from the 63-trial diagnostic split</title>",
        '<rect width="1160" height="516" rx="18" fill="#121d33"/>',
    ]

    def text(x, y, value, size=18, color="#f5f7ff", weight=400, align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" fill="{color}" text-anchor="{align}">{value}</text>'
        )

    text(34, 42, "CLASS COLLAPSE    /    DIAGNOSTIC SPLIT", 16, "#b4a8ff", 700)
    text(34, 86, "Where did the 63 predictions go?", 32, weight=700)
    for i, n in enumerate(["Negative", "Neutral", "Positive"]):
        x = 690 + i * 145
        parts.append(
            f'<rect x="{x}" y="65" width="17" height="17" rx="4" fill="{colors[i]}"/>'
        )
        text(x + 25, 80, n, 16)
    for i, (name, title) in enumerate([("actual", "True labels")] + rows):
        if name == "actual":
            counts = [27, 9, 27]
        else:
            cm = json.loads((ROOT / "results" / f"{name}-42.json").read_text())[
                "confusion"
            ]
            counts = [sum(col) for col in zip(*cm)]
        y = 121 + i * 48
        text(35, y + 21, title, 17, "#e4e8f8", 700 if i == 1 else 400)
        x = 255
        for j, count in enumerate(counts):
            parts.append(
                f'<rect x="{x}" y="{y}" width="{count * 10}" height="28" fill="{colors[j]}"/>'
            )
            x += count * 10
            text(
                960 + 68 * j,
                y + 21,
                count,
                19,
                ["#b6a9ff", "#ffc37b", "#67efc7"][j],
                700,
                "end",
            )
    text(
        35,
        485,
        "Held-out participants 16–18    /    Video DE    /    One seed    /    Counts follow the legend order",
        17,
        "#bccce2",
    )
    (ROOT / "docs" / "ablation.svg").write_text("\n".join(parts) + "\n</svg>\n")


def participants():
    models = json.loads((ROOT / "results/uncertainty.json").read_text())["models"]

    def balanced(cm):
        return sum(row[i] / sum(row) for i, row in enumerate(cm)) * 100 / 3

    trial, session = (models[k]["participant_confusions"] for k in ("trial_z", "session_z"))
    delta = sorted(round(balanced(b) - balanced(a), 6) for a, b in zip(trial, session))
    scale = 115 / max(abs(v) for v in delta)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 415">',
        '<rect width="1160" height="415" rx="18" fill="#f6f8fc"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#132843">',
        '<text x="44" y="46" font-size="17" font-weight="bold" fill="#6049a9">RBF SVM   /   PAIRED COMPARISON</text>',
        '<text x="43" y="89" font-size="30" font-weight="bold">Session calibration helps 28 of 54 participants</text>',
        '<text x="44" y="123" font-size="18">Change in balanced accuracy vs. trial scaling, in percentage points · one bar per participant</text>',
        '<path d="M44 255H1116" stroke="#91a8c5"/>',
    ]
    for i, v in enumerate(delta):
        color = "#6049a9" if v > 0 else "#c55a35" if v < 0 else "#91a8c5"
        parts.append(
            f'<rect x="{48 + i * 19.8:.1f}" y="{255 - max(0, v * scale):.2f}" '
            f'width="15" height="{max(2, abs(v * scale)):.2f}" rx="2" fill="{color}">'
            f'<title>{v:+.2f} pp</title></rect>'
        )
    for x, anchor, label in [(44, "start", f"23 lower · {delta[0]:.1f} pp minimum"),
                             (580, "middle", "3 unchanged"),
                             (1116, "end", f"28 higher · {delta[-1]:+.1f} pp maximum")]:
        parts.append(f'<text x="{x}" y="395" font-size="18" text-anchor="{anchor}">{label}</text>')
    (ROOT / "docs/participants.svg").write_text("\n".join(parts) + "\n</g></svg>\n")


if __name__ == "__main__":
    draw()
    ablation()
    participants()
