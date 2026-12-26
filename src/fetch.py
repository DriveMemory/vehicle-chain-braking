"""Stage US DOT public files only. Does not run any scientific analysis.
Run from project root with python src/fetch.py. Gzip hashes can differ by compressor.
NGSIM: use --ngsim for a new local copy of the public 2-site extract."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io, json, hashlib, gzip, requests, csv, sys, time, urllib.parse, datetime
D=Path('data')
D.mkdir(exist_ok=True)
BASE='https://data.transportation.gov'
TG=['7zjf-a4zf','tpsq-zrwa','9uas-hf8b','6a6e-vfvi','97n2-kuqi']
def fetch_one(code):
    path=D/f'{code}.json'
    if not path.exists():
        r=requests.get(f'{BASE}/api/views/{code}.json',timeout=(20,60))
        r.raise_for_status()
        assert r.json()['id']==code
        path.write_bytes(r.content)
    return json.loads(path.read_bytes())
def attachment(t):
    c,a=t
    name=a['filename']
    assert Path(name).name==name
    dest=D/(c+'_'+a['assetId'][:8]+'_'+name.replace(' ','_'))
    if dest.exists():return
    url=f"{BASE}/api/views/{c}/files/{a['assetId']}?filename="+urllib.parse.quote(name)
    r=requests.get(url,timeout=(25,90))
    r.raise_for_status()
    assert len(r.content)>20 and (r.content.startswith(b'PK') if name.endswith('.xlsx') else (b',' in r.content[:1100] and b'<html' not in r.content[:512].lower()))
    dest.write_bytes(r.content)
def download(t):
    c,tag,n,where=t
    target=D/(tag+'.csv.gz')
    cert=D/(tag+'.receipt.json')
    if target.is_file() and cert.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==json.loads(cert.read_bytes())['sha256']:
        print(tag,'verified existing receipt');return
    tmp=D/(tag+'.partial')
    cols=[e['fieldName'] for e in fetch_one(c)['columns']]
    url=f'{BASE}/resource/{c}.csv?$limit={n+1}'+where
    start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(tag,'request',n,url,flush=True)
    with requests.get(url,stream=True,timeout=(30,300)) as r:
        r.raise_for_status()
        h=hashlib.sha256()
        size=0;nl=0;last=b''
        with tmp.open('wb') as out,gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0,compresslevel=3) as f:
            for buf in r.iter_content(1<<18):
                if not buf:continue
                if size==0:
                    assert next(csv.reader([buf.splitlines()[0].decode('utf-8-sig')]))==cols,buf[:125]
                size+=len(buf);nl+=buf.count(b'\n');last=buf[-1:]
                assert size<(n+5)*480
                h.update(buf);f.write(buf)
        rows=nl-1+int(last!=b'\n')
        if rows!=n:raise ValueError((tag,rows,n))
        receipt=dict(id=c,url=r.url,tag=tag,accessed=start,rows=rows,fields=cols,csv_sha256=h.hexdigest(),sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
        tmp.replace(target)
        cert.write_text(json.dumps(receipt,indent=2)+'\n')
        print(tag,'OK',rows,size,flush=True)
def task(x):
    for k in range(3):
        try:
            if len(x)==2:attachment(x)
            else:download(x)
            return True
        except Exception as e:
            print(x[0],str(e)[:190],flush=True)
            time.sleep(3*(k+1))
    return False
if __name__=='__main__':
    tabs=[];maps=[]
    for c in TG:
        a=fetch_one(c)
        tabs.append((c,c,int(a['columns'][0]['cachedContents']['count']),''))
        maps.extend((c,b) for b in a['metadata']['attachments'] if b['filename'].endswith(('.csv','.xlsx')))
    c='8ect-6jqj';fetch_one(c)
    if '--ngsim' in sys.argv:
        for site in ['i-80','us-101']:
            # The release lists a row count for each of four locations.
            column=next(i for i in fetch_one(c)['columns'] if i['fieldName']=='location')
            n=int(next(x['count'] for x in column['cachedContents']['top'] if x['item']==site))
            tabs.append((c,site,n,"&$where=location='"+site+"'"))
    with ThreadPoolExecutor(max_workers=3) as t:
        tests=list(t.map(task, [tabs[0],tabs[1]]+maps+tabs[2:]))
    print('requested',len(tests),'successful',sum(tests))
    if not all(tests): raise SystemExit(1)
