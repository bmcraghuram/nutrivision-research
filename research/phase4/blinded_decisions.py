"""Recorded contact-sheet review decisions, made before Phase 4 external inference.

Review is AI assisted, source supported and weakly annotated, not expert ground truth.
All candidate ordinals are bound to the sealed acquisition ordering.
"""
from research.phase4.common import ROOT,read,write

EXCLUDED={2,3,4,9,12,28,31,43,44,45,47,55,56,57,58,59,60,61,62,63,64,65,66,68,69,70,71,72,73,75,81,84,85,88,90,94,99,105,111,
          117,123,124,125,126,127,128,129,130,131,133,136,142,143,145,148,151,152,153,154,155,157,158,160,161,170,171,173,176,180,186,188,189,192,194,195,196,198,199,207,214,217,219,222,223,228,229,231,237}
EXCLUDED.update({241,244,245,256,263,266,269,270,271,272,273,276,282,283,284,286,287,289,290,295,298,300,302,305,307,309,312,313,314,315,316,317,318,319,320,322,323,325,329,330,331,336,337,338,339,342})
MULTIPLE={11,15,16,17,18,20,21,22,24,25,29,30,32,33,34,35,36,37,39,40,41,42,48,49,50,54,74,76,82,83,89,91,95,96,100,102,108,109,112,113,114,115,121,132,134,144,146,149,150,163,164,167,168,169,182,185,191,200,204,208,209,210,224,225,226,227,232,233,234,235,236,238,239,240}
EXTRAS={11:['ice_cream'],36:['pizza'],37:['pizza'],39:['hamburger'],40:['hamburger'],41:['hamburger'],42:['hamburger'],74:['french_fries'],108:['french_fries'],114:['chicken_curry'],185:['hamburger'],191:['french_fries'],210:['sushi']}
EXTRAS[267]=['omelette']
MULTIPLE.update({242,243,247,249,250,251,253,259,260,261,262,267,268,274,275,277,278,279,280,281})
BOXES={35:[0,.15,.5,.95],36:[.05,0,1,.5],37:[.5,.25,1,1],38:[.05,.1,1,1],39:[.55,.1,1,.9],40:[0,.05,.65,1],41:[0,.15,.65,1],42:[0,.2,.65,1],48:[0,0,.5,.7],49:[0,0,.5,1],50:[.02,.3,.55,1],51:[0,0,1,1],52:[.05,.05,1,1],53:[0,.2,1,1],54:[0,.35,.9,1],74:[.05,.2,.95,1],95:[.2,.35,.85,1],96:[.1,.15,.95,.95],97:[.1,.05,.95,.95],98:[.3,.1,.95,.8],100:[0,.25,.75,1],101:[.1,.05,.9,.95],102:[.2,.15,.8,.9],103:[.15,.25,.9,.9],104:[.05,.05,.95,.95],107:[.15,.3,.95,.75],108:[.25,.4,1,1],109:[0,.2,.6,1],112:[.2,.2,.85,.85],113:[.1,.35,.95,1],114:[.3,.05,.85,.6]}


def run():
    if (ROOT/'external_confirmation.seal.json').exists():raise ValueError('Cannot overwrite sealed annotations')
    rows=read(ROOT/'review/ordered_candidates.json')
    # Extend this bound only after actually viewing the additional contact sheets.
    reviewed=342
    if len(rows)!=342 or reviewed!=len(rows):raise ValueError('Review not yet complete; do not seal unreviewed images')
    annotations={}
    for number,row in enumerate(rows,1):
        labels=([row['source_class']] if row['kind']=='known' else [])+EXTRAS.get(number,[])
        annotations[row['sample_id']]=dict(status='exclude' if number in EXCLUDED else 'include',
            reason='Wrong search referent, non-food representation, uncertain primary label, unfinished dish, or visually redundant prior/current scene.' if number in EXCLUDED else 'Natural photograph visibly supports source-named primary class; single AI-assisted metadata/visual review.',
            contact_sheet_ordinal=number,known_labels=labels,multiple_foods=number in MULTIPLE,multilabel_eligible=number not in {50,82,134,185,267},
            primary_box=BOXES.get(number),box_scope='Coarse AI-assisted visible extent, no human/expert box adjudication; diagnostic only' if number in BOXES else None)
    write(ROOT/'review/annotations.json',annotations)


if __name__=='__main__':run()
