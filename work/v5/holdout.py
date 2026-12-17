"""Exclude legacy training studies from all comparisons, without editing the original logs."""
from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent
prior=json.loads((base/'legacy-training.json').read_text())
assert hashlib.sha256((base/'src/average.pt').read_bytes()).hexdigest()=='83bce5123e6c5abc8911829fbcd9c7a7b42eb3fb68096571e9426d784f3568ec'
exclude=set(prior['studies'])
def paired(group):
    r=json.loads((base/'records'/f'paired-frozen-{group}.json').read_text())['rows']
    common={v['study'] for v in r['v4']}&exclude
    assert common==({'03'} if group=='fresh' else set())
    result={name:[v for v in rows if v['study'] not in exclude] for name,rows in r.items()}
    assert all([v['digest'] for v in rows]==[v['digest'] for v in result['v4']] for rows in result.values())
    return result
