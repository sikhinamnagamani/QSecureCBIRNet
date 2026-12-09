import argparse,json,pathlib
import numpy as np
from scipy.stats import t
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('runs',nargs='+'); p.add_argument('--out',default='summary'); a=p.parse_args(); out=pathlib.Path(a.out); out.mkdir(exist_ok=True); rows=[json.loads((pathlib.Path(r)/'metrics.json').read_text()) for r in a.runs]; summary={}
for k in rows[0]:
    v=np.array([r[k] for r in rows]); sd=v.std(ddof=1) if len(v)>1 else 0.; summary[k]={'mean':float(v.mean()),'sd':float(sd),'ci95_halfwidth':float(t.ppf(.975,len(v)-1)*sd/np.sqrt(len(v))) if len(v)>1 else None}
(out/'summary.json').write_text(json.dumps(summary,indent=2)); keys=[k for k in summary if k.startswith('P@')]; plt.bar(keys,[summary[k]['mean'] for k in keys],yerr=[summary[k]['sd'] for k in keys]); plt.ylabel('Precision'); plt.xlabel('Retrieval cutoff'); plt.tight_layout(); plt.savefig(out/'precision.png',dpi=600); plt.savefig(out/'precision.pdf')
