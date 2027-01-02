"""Checkpoint exact features for every currently complete CPSC-Extra pair.
(Verbatim from the session that produced the external results; imports 13.)"""
import concurrent.futures, importlib, os, pickle, sys
from pathlib import Path
from tqdm import tqdm
sys.path.insert(0,'/home/user/ecg_reanalysis/scripts')
m=importlib.import_module('13_extract_cpsc_extra_features')
root=Path(m.ROOT);ck=Path(m.CKPT);ck.mkdir(parents=True,exist_ok=True)
stems=sorted(str(p)[:-4] for p in root.rglob('*.hea')
             if Path(str(p)[:-4]+'.mat').exists())
todo=[s for s in stems if not (ck/f'{Path(s).name}.pkl').exists()]
print(f'Complete pairs now {len(stems)}; checkpointed {len(stems)-len(todo)}; todo {len(todo)}',flush=True)
with concurrent.futures.ProcessPoolExecutor(max_workers=min(20,os.cpu_count() or 4)) as ex:
    for r in tqdm(ex.map(m.worker,todo,chunksize=4),total=len(todo),desc='Pre-extract exact CPSC'):
        with open(ck/f"{r['record_id']}.pkl",'wb') as f:
            pickle.dump(r,f,pickle.HIGHEST_PROTOCOL)
print('CHECKPOINTED TOTAL',len(list(ck.glob('Q*.pkl'))),flush=True)
