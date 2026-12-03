"""Create and actually execute an offline, real-evidence validation notebook."""
from pathlib import Path


def run():
    import nbformat
    from nbclient import NotebookClient
    notebook=nbformat.v4.new_notebook();notebook.metadata.kernelspec=dict(display_name='Python3',language='python',name='python3')
    notebook.cells=[
        nbformat.v4.new_markdown_cell('# NutriVision CPU validation\n\nExecuted analysis of real committed evidence. This notebook performs no fitting, test tuning, synthetic performance generation or GPU training. Source/label/selection boundaries remain unchanged.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, numpy as np\nfrom sklearn.metrics import accuracy_score, f1_score, roc_auc_score\nroot=Path('research/results/phase4_v1')\nreport=json.loads((root/'external_confirmation/report.json').read_text())\na=np.load(root/'external_confirmation/predictions.npz',allow_pickle=False)\nknown=a['labels']>=0\npred=a['logits'].argmax(1)\nactual={'accuracy':accuracy_score(a['labels'][known],pred[known]),'macro_f1':f1_score(a['labels'][known],pred[known],labels=range(10),average='macro',zero_division=0),'ood_auroc':roc_auc_score(known,a['embedding_distance'])}\nfor key,value in actual.items():\n    assert np.isclose(value,report['primary'][key],atol=1e-12)\nprint({'n_real_images':len(known),'n_known':int(known.sum()),'independent_metrics':actual})"),
        nbformat.v4.new_code_cell("head=np.load('research/results/phase2_v1/candidate/linear_head.npz',allow_pickle=False)\nnp.testing.assert_allclose(a['features']@head['weight'].T+head['bias'],a['logits'],atol=3e-6,rtol=3e-5)\nprint('Saved full-image logits reconstructed from actual learned head and cached embeddings.')"),
        nbformat.v4.new_code_cell("statistics=json.loads((root/'adaptation_statistics.json').read_text())\n[(s['method'],s['mean_audit_macro_f1'],s['seed_standard_deviation'],s['seed_values']) for s in statistics]"),
        nbformat.v4.new_code_cell("from IPython.display import display, Image\ndisplay(Image(filename=str(root/'figures/confirmation_generalization.png')))\ndisplay(Image(filename=str(root/'figures/adaptation_seeds_and_trajectories.png')))"),
        nbformat.v4.new_markdown_cell('Intervals condition on observed images/classes and fixed models; seed variability is separate. Official data have historical exposure. External labels and boxes have one AI-assisted reviewer. Multi-label contrasts are exploratory, and no new winner or algorithmic novelty is established. See technical_handoff/RESEARCH_LIMITATIONS.md.')]
    path=Path('research/phase4/CPU_Validation.ipynb');NotebookClient(notebook,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(Path.cwd())}}).execute();nbformat.write(notebook,path)
    print('Real-evidence validation notebook executed',flush=True)


if __name__=='__main__':run()
