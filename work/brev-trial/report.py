from pathlib import Path
import csv,json,hashlib,zipfile
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'
r=root/'results'
history=json.loads((r/'history.json').read_text())
test=json.loads((r/'full-fields.json').read_text())
best=min(history,key=lambda row:row['validation_loss'])
doc=['# What changed when we trained on the A100?', '',
'Light My Cells 2 · Best Focus · Deepak Jain · December 16, 2026','',
'## Research question','',
'Can the same visual features produce better nucleus and mitochondria predictions if we adjust only how the model combines those features? Those two structures accounted for 65% of the difference between our 50th-place entry and the 10th entry on the December 16 mock leaderboard.','',
'## How to read the experiment','',
'1. We started with the weights from V3. A model converts an image into 16 maps of visual features. The last layer multiplies these maps by learned numbers and adds a bias for each output. We updated 34 numbers in that layer. The other two outputs kept their original weights.',
'2. Each training step showed the network a batch of 12 image crops with matching fluorescence measurements. We sampled from 1,080 crops taken from 90 fields in 14 studies. Only measured channels contributed to the loss.',
'3. Every 100 steps we tested 120 fixed crops from 30 fields across seven other studies. We chose the checkpoint with the lowest combined validation loss. A lower loss means the predictions match the measured images better under this particular formula.',
'4. We compared full images using 10 local metrics for the two affected channels. Six additional studies with 18 fields had no role in this training run or checkpoint choice. These studies have been used for previous experiments, so this is a repeat evaluation.','',
'## Validation during training','',
'Step 0 is the starting checkpoint. Lower error and higher Pearson correlation are better. The error values here use normalized crop intensities.','',
'| Step | Validation loss | Nucleus error | Mitochondria error | Nucleus correlation | Mitochondria correlation |',
'|---:|---:|---:|---:|---:|---:|']
for h in history:
    label=str(h['step'])
    if h==best:label='**'+label+'**'
    doc.append('| '+label+' | '+' | '.join(f'{v:.5f}' for v in [h['validation_loss'],*h['mae'],*h['pcc']])+' |')
doc+=['',f"The lowest crop loss occurred at step {best['step']}. The full-image comparison used `{test['tested']}`. "+('The initial checkpoint won on crops, so the final trained weights were checked separately for diagnostic purposes.' if not best['step'] else ''),'','## Full-image comparison on the six evaluation studies','',
'| Metric | Better direction | V3 | Trial |','|---|---|---:|---:|']
val=test['heldout']['delta']
for k,v in val['baseline'].items():
    direction='Higher' if k.endswith(('PCC','SSIM')) else 'Lower'
    doc.append(f"| {k} | {direction} | {v:.6f} | {val['candidate'][k]:.6f} |")
doc+=['','PCC measures correlation. SSIM measures structural similarity. MAE measures average absolute error. E_dist and C_dist measure Euclidean distance and cosine distance. Local normalization can differ from the official scorer.','']
for tag in ['development','heldout']:
    d=test[tag]['delta']
    doc.append(f"On the {tag} set, {d['wins']} metrics improved and {d['losses']} declined.")
doc+=['','## Decision','',
'Keep V3 for submissions. The trial lowered the crop loss by 0.0351 (9.95%). Full images tell a different story. On the six held-out studies all five mitochondrial measures improved, but nucleus structural similarity fell from 0.7194 to 0.6812. Nucleus mean absolute error rose from 0.0873 to 0.1006. Only one mitochondrial measure improved on the development set. Check whether retaining the original nucleus output and improving mitochondrial detail works across new studies before using a submission.','',
'The training loss combines several measures on individually cropped, scaled images. The full-image scores normalize each whole image by its percentiles. An improvement in one calculation need not carry over to the other. Steps 0 through 600 took about six seconds on the A100 once the data and model were loaded. Provisioning, installation, transfer and evaluation took additional time.','',
'## What to retain','',
'V3 remains the official submission. These local metrics cannot establish a new leaderboard rank. Before using a submission, compare both splits, check for losses in image structure and test the full offline container.','',
'The archive contains training code, crop coordinates, starting and trained checkpoints, logs, environment versions, and evaluation results. The raw microscopy data stays in the local cache. To reproduce training with the local cache, use the project folder structure and run `prepare_crops.py` from `work/brev-trial`, then run `python pilot.py --device cuda --steps 600 --batch 12` in the input directory with an empty results destination. The CPU and GPU may produce small numerical differences.']
name='A100-Training-Notes.md'
(out/name).write_text('\n'.join(doc)+'\n')
with zipfile.ZipFile(out/'A100-Training-Run.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(out/name,name)
    for p in [root/'validate.py',root/'prepare_crops.py',root/'report.py',root/'train_locations.json',root/'dev_locations.json',*sorted((root/'input').glob('*.py')),root/'input/average.pt',root/'input/SHA256SUMS',*sorted(r.glob('*'))]:
        if p.is_file():z.write(p,'work/brev-trial/'+str(p.relative_to(root)))
with zipfile.ZipFile(out/'A100-Training-Run.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'verified archive entries')
