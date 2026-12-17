import urllib.request as u,urllib.parse as p, http.cookiejar, json, re,datetime
from pathlib import Path
url="https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/"
o=u.build_opener(u.HTTPCookieProcessor(http.cookiejar.CookieJar()))
s=o.open(url,timeout=15).read().decode()
csrf=re.search('name="csrfmiddlewaretoken" value="([^"]+)"',s).group(1)
data={'draw':1,'start':0,'length':100,'search[value]':'','search[regex]':'false','order[0][column]':0,'order[0][dir]':'asc'}
for i in range(19):
 for k,v in dict(data=i,name="",searchable="true",orderable="true" if i<5 else "false",**{'search[value]':'','search[regex]':'false'}).items():data[f'columns[{i}][{k}]']=v
r=o.open(u.Request(url,data=p.urlencode(data).encode(),headers={'Referer':url,'X-CSRFToken':csrf,'X-Requested-With':'XMLHttpRequest','Accept':'application/json'}),timeout=20)
j=json.load(r)
print(j['recordsTotal'],len(j['data']))
print([(a[0].strip(),re.sub('<[^>]*>','',a[4]).strip(),re.findall('href="(.*?)"',a[4])) for a in j['data'] if 'deepujain' in str(a) or a[0].strip() in ('1st','10th')])
Path('board-current.json').write_text(json.dumps(dict(when=datetime.datetime.now().astimezone().isoformat(),**j)))
