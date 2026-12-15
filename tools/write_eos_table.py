"""Write the LaTeX table of equations of state for the paper from the Section 6 grid, to
``paper/md/eos_table.tex`` and between the markers of ``paper/md/methods.tex``.

    conda run -n grb-env python tools/write_eos_table.py

Masses, radii and edges come from ``grb_classification``; the Model A shares at z = 0 come
from ``plots/cache/interactive_rates.npz``, which is refused if it is stale.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from grb_classification import EOS_FID, EOS_MODELS, EOS_OWN_EDGES  # noqa: E402
from grb_interactive import (  # noqa: E402
    MASS_PLANE_CACHE,
    RATES_CACHE,
    load_interactive_grid,
    position,
    rate_shares,
)

OUT = os.path.join(_ROOT, "paper", "md", "eos_table.tex")
METHODS = os.path.join(_ROOT, "paper", "md", "methods.tex")
BEGIN, END = "% BEGIN eos_table", "% END eos_table"
KASHYAP = ("SLy", "SFHo", "BLh", "DD2")
LABELS = {EOS_FID: "Fiducial", "DSH large Mmax": r"DSH large $M_{\rm max}$"}
SB, LB_DISK = "sbGRB + blue KN", "lbGRB + red KN (BHNS disk)"


def _edge(k: float) -> str:
    """Two decimals, or three where the third matters (APR: 1.305 against 1.30)."""
    return f"{k:.2f}" if abs(round(k, 2) - k) < 1e-9 else f"{k:.3f}"


def table(grid: dict) -> str:
    """One row per EOS: inputs, own edges, and Model A class shares at z = 0."""
    rows = []
    for name, eos in EOS_MODELS.items():
        own = EOS_OWN_EDGES.get(name)
        shares = [
            rate_shares(grid, position(grid, eos=name, own_edges=flag), "A")
            for flag in (False, True)
        ]
        source = "" if own is None else "a" if name in KASHYAP else "b"
        label = LABELS.get(name, name) + (rf"\tablenotemark{{{source}}}" if source else "")
        edges = (
            [r"\nodata"] * 3 if own is None else [_edge(own[k]) for k in ("k_vl", "k_ls", "k_pc")]
        )
        own_share = r"\nodata" if own is None else f"{100 * shares[1]['BNS']['share'][SB]:.1f}"
        cells = [
            label,
            f"{eos['m_tov']:.2f}",
            f"{eos['R_1p4_km']:.2f}",
            *edges,
            f"{shares[0]['BNS']['R']:.1f}",
            f"{100 * shares[0]['BNS']['share'][SB]:.1f}",
            own_share,
            f"{shares[0]['BHNS']['R']:.1f}",
            f"{100 * shares[0]['BHNS']['share'][LB_DISK]:.1f}",
        ]
        rows.append(" & ".join(cells))
    body = " \\\\\n".join(rows)
    return rf"""% Written by tools/write_eos_table.py; rerun it instead of editing the numbers.
\begin{{deluxetable*}}{{lcccccccccc}}
\tablecaption{{Model A at $z = 0$ for different equations of state.\label{{tab:eos}}}}
\tablehead{{
\colhead{{EOS}} & \colhead{{$\Mtov$}} & \colhead{{$R_{{1.4}}$}} & \colhead{{$k_1$}} & \colhead{{$k_2$}} & \colhead{{$k_3$}} &
\colhead{{$\mathcal{{R}}_{{\rm BNS}}$}} & \colhead{{sbGRB}} & \colhead{{sbGRB, own $k$}} &
\colhead{{$\mathcal{{R}}_{{\rm BHNS}}$}} & \colhead{{lbGRB}} \\
\colhead{{}} & \colhead{{($\Msun$)}} & \colhead{{(km)}} & \colhead{{}} & \colhead{{}} & \colhead{{}} &
\colhead{{($\Gpcyr$)}} & \colhead{{(\%)}} & \colhead{{(\%)}} &
\colhead{{($\Gpcyr$)}} & \colhead{{(\%)}}
}}
\startdata
{body} \\
\enddata
\tablenotetext{{a}}{{$\Mtov$, $R_{{1.4}}$ and $k_3$ from \citet[Table I]{{kashyap2022}}.}}
\tablenotetext{{b}}{{$\Mtov$, $R_{{1.4}}$ and $k_3 = M_{{\rm thresh}}/M_{{\rm max}}$ from \citet[Table III]{{kochankovski2025}}. DSH are the ``fiducial'' and ``large $M_{{\rm max}}$'' tables of \citet[Table I]{{du2022}}.}}
\tablecomments{{$k_1$, $k_2$, $k_3$ are the edges $M_{{\rm VL}}$, $M_{{\rm LS}}$, $M_{{\rm PC}}$ of each EOS in units of its own $\Mtov$. The column ``sbGRB'' uses the \citet[Table 1]{{chen2026}} values 1.12, 1.36 and 1.43 for every EOS, our default; ``own $k$'' uses the values listed. $k_1$ is the maximum mass of a uniformly rotating NS, from \citet[Eq.~10, Table 1]{{gao2020}} for SLy, DD2 and APR (their AP4) and their typical 1.2 for the rest. $k_2 = 1.30$ is the transition \citet[Sec.~III.C]{{perna2025}} find over 12 EOSs together (a broad one, 1.3 to 1.4), not a value per EOS. The cold-stability cut uses the $\Mtov$ of the row. The lbGRB share of BHNS mergers is for $a_{{\rm BH}} = 0.5$. All GRB shares are upper limits, because every engine is assumed to launch a jet.}}
\end{{deluxetable*}}
"""


def splice(draft: str, text: str) -> str:
    """The methods draft with the table between its markers replaced by ``text``."""
    if draft.count(BEGIN) != 1 or draft.count(END) != 1:
        raise ValueError(f"the draft needs one '{BEGIN}' and one '{END}' line")
    head, rest = draft.split(BEGIN)
    marker = rest.split("\n", 1)[0]
    return head + BEGIN + marker + "\n" + text + END + rest.split(END)[1]


def main() -> None:
    grid = load_interactive_grid(
        os.path.join(_ROOT, RATES_CACHE), os.path.join(_ROOT, MASS_PLANE_CACHE)
    )
    text = table(grid)
    with open(OUT, "w") as f:
        f.write(text)
    with open(METHODS) as f:
        draft = splice(f.read(), text)
    with open(METHODS, "w") as f:
        f.write(draft)
    print(text)


if __name__ == "__main__":
    main()
