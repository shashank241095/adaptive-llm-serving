#!/usr/bin/env python3
"""Record source provenance and exact CSV headers before analysis."""
import csv
from common import paths,sha,write_csv,write_json,FOCUSED,read_json

def main():
    root,out=paths(__doc__)
    files=[]; schemas=[]
    for base in ('app','analysis','experiments','results','recovery','logs'):
        if not (root/base).is_dir(): continue
        for p in sorted((root/base).rglob('*')):
            if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts: continue
            rel=p.relative_to(root).as_posix(); files.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
            if p.suffix.lower()=='.csv':
                with p.open(newline='',encoding='utf-8-sig') as f:
                    r=csv.reader(f); fields=next(r,[]); count=sum(1 for row in r if row)
                schemas.append(dict(path=rel,data_rows=count,columns=' | '.join(fields)))
    write_csv(out/'inventory/source_files.csv',files); write_csv(out/'inventory/csv_schemas.csv',schemas)
    write_json(out/'inventory/report.json',{'project':str(root),'files':len(files),'csv_files':len(schemas),'focused_protocol':read_json(root/FOCUSED/'protocol.json')})
    print(f'INVENTORY COMPLETE: {len(files)} files; {len(schemas)} CSVs. Saved under {out}/inventory')
if __name__=='__main__': main()
