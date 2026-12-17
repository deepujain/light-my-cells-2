from predict import *
for st in '02 19 21 22 36 39 51 57 58 15 45 64 28 14 09 08 20 43 60 62 72'.split():
 for p in sorted(Path('raw').glob(st+'-*.json'))[:1]:
    for mode in ('dic','pc','bf'):
        if mode in json.load(open(p)):run(p.stem+'-'+mode)
