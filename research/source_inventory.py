"""Inventory tracked source and evidence without executing historical notebooks."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],text=True).splitlines()
    rows=[]
    for name in paths:
        if name=='research/results/source_inventory.json':continue
        p=Path(name)
        raw=p.read_bytes();row=dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        if p.suffix=='.py':
            tree=ast.parse(raw,filename=name)
            row.update(functions=sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) for n in ast.walk(tree)),syntax='valid')
        if p.suffix=='.ipynb':
            notebook=json.loads(raw);row['code_cells']=sum(c['cell_type']=='code' for c in notebook['cells'])
            row['stored_outputs']=sum(bool(c.get('outputs')) for c in notebook['cells'])
        rows.append(row)
    out=Path('research/results/source_inventory.json')
    out.write_text(json.dumps(dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                                 note='Nonignored working-tree bytes captured before the final commit. base_commit is the starting HEAD. Syntax/inventory is not proof of scientific validity.',files=rows),indent=2))


if __name__=='__main__':main()
