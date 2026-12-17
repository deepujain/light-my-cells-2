"""Collect the first three matched fields per independent study for actin and tubulin."""
from pathlib import Path
from official_focus import get_study
from calibration_cache import ROOT,DEV,CHECK
from focus_refine import read_json
from runtime import CHANNELS

STUDIES={'36':'both','39':'both','43':'actin','60':'actin','62':'tubulin','64':'tubulin','72':'both'}
def members():
    plan=read_json(Path('runs/confirmation-plan.json'))
    used=set(plan['training']+plan['development']+plan['studies']+CHECK)
    if set(STUDIES)&used:raise ValueError('Reused study')
    for st,c in STUDIES.items():
        yield st,tuple(CHANNELS[2:]) if c=='both' else (c,)

if __name__=='__main__':
    for st,targets in members():
        get_study(ROOT,st,n=3,targets=targets,folder='cytoskeleton')
