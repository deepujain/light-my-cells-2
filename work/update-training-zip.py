from pathlib import Path
import zipfile, hashlib, os
os.chdir(Path(__file__).resolve().parents[1]/'outputs')
target=Path('Light-My-Cells-Training.zip')
temp=Path('../work/training-final.zip')
with zipfile.ZipFile(target) as z:
    names=set(z.namelist())-{'SHA256SUMS.txt'}
names.update('light-my-cells-starter/'+s for s in ['model.h5','export_weights.py','runs/pre-template-offline.json','runs/official-offline.json'])
names.update('light-my-cells-starter/'+s for s in ['LEADERBOARD.md','validate_outputs.py','runs/flip-development.json','runs/flip-separate.json','runs/mock-leaders.json','runs/tile-parity-v2.json','runs/offline-v2.json'])
names.update(str(p) for p in Path('light-my-cells-starter/runs/submitted-v1').iterdir() if p.is_file())
names.update('light-my-cells-starter/'+s for s in ['FOCUS_V3.md','verify_focus.py','calibration_cache.py','calibration_eval.py','focus_compare.py','focus_refine.py','focus_v3_audit.py','official_focus.py','revised_planes.py','v3_pairs.py'])
names.update(str(p) for p in Path('light-my-cells-starter/runs/calibration').rglob('*') if p.suffix in ('.pt','.json'))
names.update('light-my-cells-starter/'+s for s in ['cytoskeleton.py','cytoskeleton_data.py','verify_cytoskeleton.py','leaderboard_gaps.py'])
names.update(['Best-Focus-Rank-Gaps.csv','Best-Focus-Independent.csv','Best-Focus-Metrics.csv','Best-Focus-Local-Comparison.csv'])
names.update('light-my-cells-starter/'+s for s in ['FILTERED_RELEASE.md','build_v3.py','verify_v3.py','runs/calibration/cytoskeleton/runtime-v3.py'])
checks=[]
with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in sorted(names):
        blob=Path(name).read_bytes()
        z.writestr(name,blob)
        checks.append(hashlib.sha256(blob).hexdigest()+'  '+name)
    z.writestr('SHA256SUMS.txt','\n'.join(checks)+'\n')
with zipfile.ZipFile(temp) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS.txt').decode().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256(z.read(name)).hexdigest()==digest
temp.replace(target)
print(len(checks),'files verified')
