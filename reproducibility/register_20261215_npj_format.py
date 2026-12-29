"""Text anchor of the linearity path counts after the linearity methods moved from the SI to the
main Methods (2026-12-15, npj format). The SI results sentence still prints all four numbers; the
claim now names that sentence explicitly. Run from the repository root:
python reproducibility/register_20261215_npj_format.py
"""
from pathlib import Path

TOML = Path(__file__).resolve().parents[1] / "reproducibility" / "claims.toml"
text = TOML.read_text()
anchor = 'id = "linearity_paths"\n'
line = "printed_tex = ['1{,}000$ Alex-MP-20 parents', '6{,}000', '17{,}998', '13{,}525$ paths']\n"
if line not in text:
    i = text.index(anchor) + len(anchor)
    TOML.write_text(text[:i] + line + text[i:])
print("ok")
