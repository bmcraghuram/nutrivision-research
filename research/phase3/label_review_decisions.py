"""Recorded AI-assisted blinded decisions after inspecting all 199 contact-sheet images.

Numbers refer to original page_* or remaining_page_* contact sheets. Decisions were
made without external model outputs; rejected search hits remain in the audit.
"""
from research.phase3.common import ROOT,read,write


def run():
    if (ROOT/'external_manifest.seal.json').exists():raise ValueError('External labels already sealed; cannot rewrite review decisions')
    folder=ROOT/'external_review';first=read(folder/'proposed.json');remaining=read(folder/'remaining.json')
    if len(first)!=133 or len(remaining)!=66:raise ValueError('Contact sheet ordering changed')
    include1={1,2,3,6,9,11,12,13,17,20,21,22,23,24,25,27,29,30,31,32,33,34,35,36,37,39,42,43,46,47,50,52,53,
              54,55,56,57,58,59,60,61,66,67,68,69,73,78,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,105,106,107,108,109,
              114,115,116,117,118,119,120,121,122,124,125,126}
    include2={1,3,5,6,7,8,9,10,11,12,13,14,15,16,17,18,21,23,25,26,27,28,29,32,35,36,38,40,43,44,45,46,47,48,49,50,53,59,63,64}
    multiple1={1,6,17,23,31,32,33,34,35,36,37,39,54,55,56,58,59,60,61,69,78,84,86,89,91,92,93,94,95,96,97,109,115,119,120,122,125}
    multiple2={6,9,10,11,12,13,14,15,16,18,23,26,27,28,40,43,44,45,46,49,50}
    decisions={};rows=[];counts={}
    for group,selected,multi,prefix in [(first,include1,multiple1,'page'),(remaining,include2,multiple2,'remaining_page')]:
        for number,row in enumerate(group,1):
            category=row['source_class'];eligible=number in selected;cap=8 if row['kind']=='known' else 4
            status='include' if eligible and counts.get(category,0)<cap else 'exclude'
            reason=('Photograph visibly contains the metadata-named dish/object; recipe identity supported by source description.' if eligible else
                    'Wrong search referent, uncertain recipe, non-photographic/composite content, or visually redundant scene; excluded during blinded review.')
            if eligible and status=='exclude':reason='Eligible photograph beyond fixed category cap, after blinded exclusions in retrieval order.'
            if status=='include':counts[category]=counts.get(category,0)+1
            decisions[row['sample_id']]=dict(status=status,reason=reason,contact_sheet_set=prefix,contact_sheet_number=number,
                multiple_foods=number in multi,known_food_present=(row['kind']=='known' or (prefix=='page' and number==122)),
                label_confidence='source-supported visual label, single AI-assisted reviewer; no independent expert adjudication')
            rows.append(row)
    write(folder/'proposed.json',rows);write(folder/'annotations.json',decisions)
    write(folder/'review_summary.json',dict(reviewed=len(rows),included=sum(d['status']=='include' for d in decisions.values()),counts=counts,
        policy='Inspect first8/4 and reserve candidates in fixed retrieval order; replace excluded hits from same acquired pool before external inference. No outcome access.',
        absent_categories=['sashimi','frozen_yogurt'],limitations='Search convenience cohort, small imbalanced classes; source metadata may be inaccurate. Flags describe visible co-occurrence, not segmentation.'))
    print(counts,flush=True)


if __name__=='__main__':run()
