"""Download the complete CPSC-Extra raw cohort from PhysioNet Challenge 2020 v1.0.2.
(Verbatim from the session that produced the external results.)"""
import requests, re, os, concurrent.futures
BASE='https://physionet.org/files/challenge-2020/1.0.2/training/cpsc_2018_extra/'
OUT='/home/user/.cache/ecg_external/cpsc_extra'
os.makedirs(OUT, exist_ok=True)
items=[]
for g in ['g1','g2','g3','g4']:
    for attempt in range(5):
        try:
            text=requests.get(BASE+g+'/', timeout=90).text
            break
        except Exception:
            if attempt==4: raise
    names=re.findall(r'href="(Q\d+\.(?:hea|mat))"', text)
    items += [(g,n) for n in names]
print('Files expected:',len(items),flush=True)
def dl(item):
    g,n=item; p=os.path.join(OUT,g,n); os.makedirs(os.path.dirname(p),exist_ok=True)
    if os.path.exists(p) and os.path.getsize(p)>0: return 0
    for attempt in range(8):
        try:
            r=requests.get(BASE+g+'/'+n,timeout=120);r.raise_for_status()
            with open(p,'wb') as f:f.write(r.content)
            return len(r.content)
        except Exception as e:
            if attempt==7:return (g,n,str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
    total=0;bad=[]
    for k,v in enumerate(ex.map(dl,items),1):
        if isinstance(v,tuple):bad.append(v)
        else:total+=v
        if k%500==0:print(k,total/1e6,'MB new, bad',len(bad),flush=True)
print('DONE',len(items),total/1e6,'MB new; bad=',bad,flush=True)
