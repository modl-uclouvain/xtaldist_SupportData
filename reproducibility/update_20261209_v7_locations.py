"""Set the v7 text location of the claims whose printed value is no longer at their v6 location (2026-12-09).

check_claims.py --tex now reads paper_v7.tex / supplementary_v7.tex and uses the `v7` field when set. For each claim
reported NOTINTEX against v7 with its v6 location, `v7` is set to the file where the value is found ("si" for text
moved to the SI in v7), or to "cut" when it is printed in neither (text removed in v7). COINCIDENTAL lists claims whose
v6 match was a substring coincidence (value not printed); they get "cut" with a note.
Run from the repository root: python reproducibility/update_20261209_v7_locations.py <v7_loc_guess.json>
"""
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
COINCIDENTAL = {"b19_F0_gen_diffcsp_auc", "b19_F10_gen_cdvae_auc", "b19_F5_gen_cdvae_auc", "b20_F9i_pooled_spearman",
                "l3_flow_decoded_n2", "tab_two_axis_gen_mattergen_novel_relaxed", "ho_incl_100"}
guess = json.load(open(sys.argv[1]))
blocks = TOML.read_text().split("\n[[claim]]\n")
n = {}
for bi, b in enumerate(blocks):
    m = re.search(r'id = "([^"]+)"', b)
    if not m or m.group(1) not in guess:
        continue
    i = m.group(1)
    loc = "cut" if i in COINCIDENTAL else guess[i][0]
    assert 'v7 = "' not in b, i
    b = re.sub(r'(\nv6 = "[^"]*")', rf'\1\nv7 = "{loc}"', "\n" + b, count=1)[1:]
    if i in COINCIDENTAL:
        b += '\nnote_v7 = "2026-12-09: the v6 text match was a substring coincidence; the value is not printed"'
    blocks[bi] = b
    n[loc] = n.get(loc, 0) + 1
TOML.write_text("\n[[claim]]\n".join(blocks))
print(n)
