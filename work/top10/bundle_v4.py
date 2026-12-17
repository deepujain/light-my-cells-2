from pathlib import Path
import hashlib,zipfile
here=Path.cwd()
base=here.parents[1]
out=base/'outputs'
tracks=['A100-Training-Curves','Best-Focus-Leaderboard','V4-Development-Ranks','V4-Full-Image-Metrics']
pictures=[out/(n+'.'+ext) for n in tracks for ext in ['pdf','svg','png']]
docs=[out/n for n in ['A100-Step-History.csv','Best-Focus-Leaderboard.csv','V4-Development-Ranks.csv','V4-Full-Image-Metrics.csv','V4-Research-Notes.md','V5-Blend-check.csv','V5-Blend-Screen.csv']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def archive(name,files):
    p=out/name
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for a in sorted(set(files)):
            if a.is_file():z.write(a, a.relative_to(base))
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        print(name,len(z.namelist()),p.stat().st_size)
archive('V4-Figures-and-Scores.zip',pictures+docs)
patterns=['release/*','release/.dockerignore','src/*.py','src/*.pt','src/*.zip','src/hf-tree.json','records/db/*.json','records/packages.txt','records/*/history.jsonl','records/*/config.json','records/*/best.pt','history.json','frozen-*.json','frozen-time.txt','offline-v4.json','figstyle.py','devrank.py','fullmetrics.py','plot.py','plan.md','*/*/summary.json']
files=[p for pat in patterns for p in here.glob(pat) if len(p.relative_to(here).parts)<4]
archive('V4-Research.zip',files+docs+pictures)
(out/'V4-SHA256.txt').write_text(''.join(sha(out/f)+'  '+f+'\n' for f in ['Light-My-Cells-2-Best-Focus-v4.tar.gz','V4-Research.zip','V4-Figures-and-Scores.zip']))
