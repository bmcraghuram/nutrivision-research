"""Expose separate completed evaluation records without modifying model/policy metadata."""
from datetime import datetime,timezone
import html
import json
import shutil
from research.phase4.common import PUBLIC,read,write,sha,frozen_identity


def run():
    out=PUBLIC/'application_evaluations';out.mkdir(exist_ok=True);source=__import__('pathlib').Path('research/results/phase3_v1/application_evaluations')
    for name in ('official','external'):shutil.copytree(source/name,out/name,dirs_exist_ok=True)
    identity=frozen_identity();r=read(PUBLIC/'external_confirmation/report.json');m=r['primary'];target=out/'external_phase4';target.mkdir(exist_ok=True)
    result=dict(created_at=datetime.now(timezone.utc).isoformat(),policy_sha256=identity['deployment_sha256'],model_sha256=identity['model_sha256'],policy=dict(method=identity['method']),
        metrics=dict(accuracy_id=m['accuracy'],coverage_id=m['known_coverage'],error_rate_accepted_id=m['accepted_known_error'],acceptance_rate_ood=m['unknown_acceptance']),
        scope='156 newly sourced confirmation photos: 75 known, 60 unfamiliar food, 21 nonfood. Session-disjoint development; single AI-assisted label review. Source-category unknowns can contain known side foods. Original model and policy unchanged.',
        primary_intervals=r['image_intervals'],capture_session_intervals=r['group_intervals'],wilson=r['wilson_reference'],predictions_sha256=r['predictions_sha256'])
    write(target/'report.json',result);write(target/'STATUS.json',dict(status='complete'))
    body='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NutriVision external confirmation</title><style>body{font:16px system-ui;max-width:960px;margin:30px auto;padding:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>New external confirmation</h1><p>'+html.escape(result['scope'])+'</p><p>No architecture, threshold or model was changed after confirmation. Intervals condition on the observed cohort and fixed model; this small convenience sample is not a population safety guarantee.</p><pre>'+html.escape(json.dumps(result,indent=2))+'</pre>'
    (target/'report.html').write_text(body,encoding='utf-8')
    photo=read('research/results/phase3_v1/external_manifest.json')[0]['provenance'];credit=f"# Screenshot attribution\n\nDesktop/mobile screenshots contain the previously evaluated photo **{photo['title']}**, by {photo['artist']}, [{photo['license']}]({photo['license_url']}), [source]({photo['page_url']}). The source photo is scaled and embedded in the application UI; no semantic image edits were made. Source image-license attribution and applicable share-alike terms remain in force. These screenshots document actual local browser execution, not classifier accuracy evidence.\n"
    (PUBLIC/'application/ATTRIBUTION.md').write_text(credit,encoding='utf-8')
    print('Separate frozen-policy evaluation integrated',flush=True)


if __name__=='__main__':run()
