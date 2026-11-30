"""Offline analysis helpers. Never write to the archived source project."""
import argparse, csv, hashlib, json, math, os
from pathlib import Path

FOCUSED = Path('results/focused_v2_283bcdd0c5ba')
PLAN = [('short','ours'), ('long','static_current'), ('short','greedy'), ('short','static_best'), ('long','static_best'), ('long','ours')]
LABEL = {'ours':'V2', 'greedy':'Greedy', 'static_best':'Static-Best', 'static_current':'Static-Current'}
COLORS = {'ours':'#0072B2', 'greedy':'#D55E00', 'static_best':'#626262', 'static_current':'#E69F00'}

def paths(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--project', required=True, type=Path, help='Extracted, read-only llm-paper source')
    p.add_argument('--out', required=True, type=Path, help='Separate final_analysis output directory')
    a=p.parse_args(); root=a.project.expanduser().resolve(); out=a.out.expanduser().resolve()
    if not (root/FOCUSED/'protocol.json').is_file(): raise SystemExit(f'Cannot find focused protocol under {root}')
    if out==root or root in out.parents or out in root.parents: raise SystemExit('Source and output must be separate, non-nested directories')
    out.mkdir(parents=True,exist_ok=True)
    return root,out

def read_json(path): return json.loads(path.read_text())
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows: raise ValueError(f'No data for {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def require(condition,message):
    if not condition: raise ValueError(message)
def number(x):
    n=float(x); require(math.isfinite(n),f'Non-finite number {x!r}'); return n
def integer(x):
    n=number(x); require(n.is_integer(),f'Expected integer {x!r}'); return int(n)
def boolean(x):
    if isinstance(x,bool): return x
    s=str(x).strip().lower(); require(s in ('true','false','1','0'),f'Invalid bool {x!r}'); return s in ('true','1')
def percentile(values,q):
    # Nearest rank, identical to the original V2 harness.
    x=sorted(values); require(bool(x),'No latency samples'); return x[math.ceil(q*len(x))-1]
def latex(s):
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$'}.get(c,c) for c in str(s))
def table_tex(path,headers,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    lines=[r'% Auto-generated from analysis CSV; requires booktabs.',r'\begin{tabular}{'+'l'+'r'*(len(headers)-1)+'}',r'\toprule',' & '.join(map(latex,headers))+r' \\',r'\midrule']
    lines.extend(' & '.join(map(latex,r))+r' \\' for r in rows)
    lines.extend([r'\bottomrule',r'\end{tabular}']); path.write_text('\n'.join(lines)+'\n')
def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':120,'savefig.dpi':300})
    return plt

def save_plot(fig,out,name):
    if os.environ.get('ARTIFACT_SKIP_FIGURES') == '1':
        return
    for ext in ('pdf','svg','png'):
        p=out/'figures'/ext/(name+'.'+ext); p.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(p,bbox_inches='tight',facecolor='white')
