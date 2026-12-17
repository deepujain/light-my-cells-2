from pathlib import Path
import json
root=Path('outputs/light-my-cells-starter')
s=json.loads((root/'runs/calibration/cytoskeleton/offline-v3.json').read_text())
p=root/'README.md'
t=p.read_text().replace('The corrected candidate is `Light-My-Cells-2-Best-Focus-v2.tar.gz`. Use that file for the current release checks.',"""The [version 3 candidate](FILTERED_RELEASE.md) is
`Light-My-Cells-2-Best-Focus-v3.tar.gz`. It adds mild smoothing to actin and
tubulin after mirrored inference. It retains the network, nucleus and
mitochondria outputs from the version 2 baseline. Neither corrected archive
has been submitted. Review the [independent comparison](../Best-Focus-Independent.csv)
and [rank analysis](LEADERBOARD.md) before interpreting these results.""")
t=t.replace('Version 2 remains the local candidate.', 'The version 2 network was retained for version 3.')
t=t.replace('[offline tests](runs/offline-v2.json)','[offline tests](runs/calibration/cytoskeleton/offline-v3.json)')
t=t.replace('python check_release.py','python verify_v3.py').replace('The v2 Docker','The v3 Docker')
t=t.replace('.venv/bin/python runtime.py --input','.venv/bin/python runs/calibration/cytoskeleton/runtime-v3.py --bundle . --input')
t=t.replace('## Rebuild in a fresh folder','## Rebuild the version 2 network in a fresh folder')
t=t.replace('only. Use the supplied candidate for evaluation.', 'only. See [version 3 packaging](FILTERED_RELEASE.md) for the additional filter.')
p.write_text(t)
p=root/'LOCAL_RELEASE.md'
p.write_text(p.read_text().replace('Use `Light-My-Cells-2-Best-Focus-v2.tar.gz` for a future mock attempt.', 'The [version 3 candidate](FILTERED_RELEASE.md) is `Light-My-Cells-2-Best-Focus-v3.tar.gz`.').replace('[v2 offline tests](runs/offline-v2.json)','[v3 offline tests](runs/calibration/cytoskeleton/offline-v3.json)'))
p=root/'FOCUS_V3.md'
p.write_text(p.read_text().replace('which remains the release candidate','which supplies the network for the [filtered release](FILTERED_RELEASE.md)'))
p=root/'FILTERED_RELEASE.md'
t=p.read_text()
t=t.replace('## Reproduction',f"""## Docker validation

We ran four full-resolution cases with networking disabled, a read-only
root filesystem, two CPU cores and 2 GiB memory. The mean wall time was
{s['mean_wall_s']:.2f} seconds and the maximum was {max(row['docker_wall_s'] for row in s['cases']):.2f} seconds under local emulation.
All 16 TIFF images passed the pixel-spacing and import checks. The mock
phase allows 300 seconds per case. Server times can differ. No challenge
score is available for this candidate.

## Reproduction""")
p.write_text(t)
