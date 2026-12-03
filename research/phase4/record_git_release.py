"""Record an already completed push; never invent the current commit's own hash."""
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
import shutil
from research.phase4.common import ROOT,PUBLIC,HANDOFF,read,write,sha


def manifest():
    files=sorted(p for base in (PUBLIC,HANDOFF) for p in base.rglob('*') if p.is_file() and p.name!='ARTIFACT_MANIFEST.json')
    value=read(HANDOFF/'ARTIFACT_MANIFEST.json');value['files']=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files];write(HANDOFF/'ARTIFACT_MANIFEST.json',value)


def run():
    def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
    if git('status','--porcelain'):raise ValueError('Commit verified work before recording the pushed release')
    head=git('rev-parse','HEAD');remote=git('ls-remote','origin','refs/heads/main').split()[0]
    if head!=remote:raise ValueError('HEAD is not yet pushed to origin/main')
    privacy=read(ROOT/'repository_privacy_check.json')
    if privacy['visibility']!='private':raise ValueError('Private repository verification missing')
    receipt=dict(status='passed',checked_at_utc=datetime.now(timezone.utc).isoformat(),research_release_commit=head,origin_main_at_check=remote,remote=git('remote','get-url','origin'),branch=git('branch','--show-current'),privacy_verification=privacy,
        scope='Research release commit was pushed and remote SHA independently checked. This receipt is subsequently committed separately to avoid self-referential commit hashes.')
    write(PUBLIC/'git_release_receipt.json',receipt)
    checks=read(PUBLIC/'release_checks.json');checks['checks'].append(dict(test='Research release commit pushed; origin/main equals local HEAD',status='passed',evidence=(PUBLIC/'git_release_receipt.json').as_posix()));write(PUBLIC/'release_checks.json',checks)
    path=HANDOFF/'RELEASE_CHECKLIST.md';value=path.read_text(encoding='utf-8').replace('- [ ] Git commit and push: verified separately through Git; see final release message.','- [x] Research release commit and push verified against origin/main: `'+head+'`. The follow-up receipt is committed separately; see final release message.');path.write_text(value,encoding='utf-8',newline='\n')
    path=HANDOFF/'FINAL_VALIDATION_REPORT.md';value=path.read_text(encoding='utf-8');value+='\nResearch release commit `'+head+'` was pushed and verified against origin/main. Repository privacy was checked through the GitHub connector. See git_release_receipt.json; this follow-up evidence is committed separately.\n';path.write_text(value,encoding='utf-8',newline='\n')
    manifest()
    subprocess.run([sys.executable,'-m','research.phase4.verify_release'],check=True)
    shutil.copyfile(ROOT/'independent_verification.json',PUBLIC/'independent_verification.json');manifest()
    subprocess.run([sys.executable,'-m','research.phase4.verify_release'],check=True)
    print('Already-pushed research release verified; commit/push the separate receipt changes',flush=True)


if __name__=='__main__':run()
