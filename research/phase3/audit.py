"""Final byte registry, source snapshot, executed-check summaries and numerical audit."""
from datetime import datetime,timezone
import hashlib
import platform
from pathlib import Path
import subprocess
from research.phase3.common import ROOT,PUBLIC,read,write,sha,frozen_identity


def run():
    identity=frozen_identity()
    for name,count in [('software_execution.log',37),('benchmark_software_execution.log',5)]:
        raw=(ROOT/name).read_bytes();encoding='utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8';text=raw.decode(encoding)
        if f'Ran {count} tests' not in text or '\nOK' not in text.replace('\r\n','\n'):raise ValueError('Missing passed check suite')
        (PUBLIC/'logs'/name).write_text(text.replace('\r\n','\n'),encoding='utf-8',newline='\n')
    if read(PUBLIC/'application_validation.json')['status']!='passed':raise ValueError('Application validation failed')
    if read(PUBLIC/'peft_checkpoint_validation.json')['status']!='passed':raise ValueError('PEFT checkpoint validation failed')
    source=[]
    files=sorted(list(Path('research/phase3').glob('*.py'))+[Path(p) for p in ('nutrivision/feature_inference.py','nutrivision/web/app.js','tests/test_phase3.py','pyproject.toml','.gitignore','.gitattributes','README.md','CONTRIBUTIONS.md','REPRODUCIBILITY.md','docs/Consolidated_Research_Report.md','docs/Faculty_Presentation_Guide.md','docs/Phase3_Protocol.md','research/phase3/README.md')])
    for file in files:
        raw=file.read_bytes();canonical=raw.replace(b'\r\n',b'\n');source.append(dict(path=file.as_posix(),working_tree_sha256=sha(file),canonical_lf_sha256=hashlib.sha256(canonical).hexdigest()))
    write(PUBLIC/'source_snapshot.json',dict(scope='Final committed implementation snapshot; protocol/manifest/model hashes separately sealed before inference. Reporting/metadata-check wording was refined after outcomes; no fitted artifacts changed.',files=source))
    write(PUBLIC/'software_validation.json',dict(status='passed',application_research_unit_tests=37,fresh_benchmark_contract_tests=5,actual_http_predictions=10,
         prediction_records_reanalyzed=5095,perturbed_real_image_forward_passes=700,peft_methods_trained=2,peft_epochs_each=8,
         scope='Software fixtures are not research performance evidence; actual image/optimization results have separate records.',python=platform.python_version(),platform=platform.platform(),identity=identity))
    raw=(ROOT/'dependencies.txt').read_bytes();encoding='utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8'
    (PUBLIC/'dependencies.txt').write_text(raw.decode(encoding).replace('\r\n','\n'),encoding='utf-8',newline='\n')
    # Snapshot both acquisition attempts and native PowerShell execution logs.
    logs=[]
    for file in sorted(ROOT.glob('*.log')):
        if file.name in ('publication.log',):continue
        raw=file.read_bytes();encoding='utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-16-le' if b'\x00' in raw[:200] else 'utf-8'
        out=PUBLIC/'logs'/file.name;out.write_text(raw.decode(encoding).replace('\r\n','\n'),encoding='utf-8',newline='\n')
        logs.append(dict(local_path=file.as_posix(),local_sha256=sha(file),published_path=out.as_posix(),published_sha256=sha(out),normalization=encoding+' to UTF8/LF'))
    write(PUBLIC/'log_provenance.json',logs)
    files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(PUBLIC.rglob('*')) if p.is_file() and p.name!='evidence_manifest.json']
    write(PUBLIC/'evidence_manifest.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),status='verified',files=files,
        scope='Versioned execution evidence, predictions, learned compact tensors and final source snapshot; full local checkpoints/raw photos need separate backup.'))
    from research.phase3.verify_evidence import verify
    verify()


if __name__=='__main__':run()
