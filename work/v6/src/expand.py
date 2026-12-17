from predict import *
# Fixed first field of each group. Score unseen labels only after freezing the model.
for st in ('76','86','74','79','81','75','77','78','80','82','83','85','87','84'):
 for _ in range(300):
    files=sorted(Path('raw').glob(st+'-*.json'))
    if files:break
    time.sleep(3)
 if not files:raise ValueError(st)
 from official_focus import table
 first=min(table(Path('.'),st),key=int)
 p=Path(f'raw/{st}-{first}.json')
 for _ in range(60):
    if p.exists():break
    time.sleep(5)
 for k in json.load(open(p)):
    if k.split('_')[0] in ('dic','bf','pc') and (st in ('75','77','78','80','82','83','85','87','84') or not k.endswith('_far')):
        run(p.stem+'-'+k)
for tag in ('76-2672','74-2477','84-2713','86-2736'):
 for k in json.load(open('raw/'+tag+'.json')):
    if k in ('dic','bf','pc'):run(tag+'-'+k)
