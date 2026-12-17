"""Write source-linked supplementary text after the locked G5 measurements."""
from pathlib import Path
import csv,json,math
from statistics import fmean
R=Path(__file__).resolve().parents[1];T=R/'tables';Q=R/'scores'


def rows(name,where=T):
    with (where/f'{name}.csv').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def text():
    head=rows('voi_training')
    train=[r for r in head if r['role']=='final']
    configs=[int(next(a['round'] for a in train if int(a['outer'])==f)) for f in range(4)]
    assert len(train)==12 and len(head)==228
    t=rows('voi');p=rows('voi_paired')
    a=[r for r in t if r['condition']=='four' and r['method']=='triage' and int(r['budget_pct'])==25]
    get=lambda x,m:next(r for r in x if r['mode']==m)
    s=[r for r in rows('voi_species',Q) if r['mode']=='global' and r['condition']=='four' and r['method']=='triage' and int(r['budget_pct'])==25]
    assert len(s)==88
    gains=[float(r['delta_f1_random']) for r in s];win=sum(x>1.e-12 for x in gains);loss=sum(x< -1.e-12 for x in gains)
    lines=['# Simulated IR reacquisition','',
        'A queue comprised the same 160 specimens under one degradation. The decision unit was one complete reacquisition. For a selected specimen the retained clean prediction from the same frozen model replaced its degraded prediction. Every unselected prediction was unchanged. This simulation assumes complete recovery of the original IR and deterministic reprocessing. It assigns no monetary cost or laboratory time.','',
        'Each generator supplied paired predictions for its degraded and original training views. Three prespecified recipes used nested sets of 18, 41 and 61 observed features. The first set summarized IR coverage, curvature, retrieval, disagreement and peak evidence. The next added the longest gap, bandwise coverage and roughness, and individual expert comparisons. The last added interactions, predicted peak support by experts and IR contrast near supported coordinates. No restored input, observed Raman target, condition name, species identifier or species size was available to the priority head at inference.','',
        'For each outer training set, a pair of training folds supplied a direct generator to the third fold. Within this third fold the head was fitted and evaluated in both directions across two fixed halves of 11 species each. Repeating this construction for all three choices of the held-out training fold gave an internal proxy comparison across the 66 training species. The 11-species tuning models differ from the final heads in sample size and training distribution. Their predictions only determined the recipe. They do not estimate final performance.','',
        'For each recipe, the score averaged the whole-panel macro F1 difference from random at 10%, 25% and 50% with weights 0.25, 0.50 and 0.25. Each term deducted 0.04 times the excess false detections per view and a further 0.08 times its positive part. The three encoders used hidden widths of 32, 40 and 48, learning rates of 0.001, 0.002 and 0.002 and count-loss weights of 1.00, 1.35 and 2.00, respectively. Each fit used 48 AdamW updates. Each configuration used the same three seeds.','',
        f'The selected recipe indices in folds 0 through 3 were {", ".join(map(str,configs))}. The 216 proxy fits and 12 final fits took {sum(float(x["seconds"]) for x in head):.2f} cumulative recorded training seconds. Final models used 480 paired training views per outer fold after locking the upstream choice. The same upstream pairs could inform generator selection and were reserved for head fitting.','',
        'The head predicted three current states and six transitions. Conditional on no initial match, the outcome was a gain or continuing failure. Conditional on a match, the outcome was loss of all matches, more matches, fewer remaining matches or an unchanged count. Additional heads estimated gained and lost identities and the change in false positives. Training weighted specimens inversely by their number within a species and condition. The marginal F1 label replaced only the given specimen within its species and condition. Each event used its training-weighted mean marginal change, falling back to the overall weighted mean for an empty class.','',
        'Priority equalled expected marginal F1 plus 0.05 times the difference between the probabilities of first gaining and losing every hit, plus 0.02 times predicted net hits, minus 0.02 times predicted excess false positives. Priorities were averaged across seeds without cross-fold recalibration. The outcome was always recomputed at the group level after allocating the entire budget. At a tied cutoff and under random allocation the reported metrics integrated all equally likely subsets at the corresponding quota. For each of 10,000 draws, species were resampled with replacement within folds and the queue was reranked with the budget applied to the resulting number of specimens. The same species draws paired methods and conditions.','',
        '## Whole-cohort outcomes','']
    for m,name in [('global','Global'),('within_fold','Within-fold')]:
        z=get(a,m)
        val=lambda k:float(z[k])
        assert val('actions')==160
        lines.append(f'{name} allocation at 25% yielded macro F1 {val("f1"):.6f}. The difference from the exact random expectation was {val("delta_f1"):+.6f} (95% percentile interval {val("delta_f1_lo"):+.6f} to {val("delta_f1_hi"):+.6f}). Total false detections changed by {val("delta_total_fp"):+.2f} ({val("delta_total_fp_lo"):+.2f} to {val("delta_total_fp_hi"):+.2f}) relative to random. Relative to no intervention, the selected observations gained {val("gained"):.2f} reference matches and lost {val("lost"):.2f}. The expected counts of newly successful and newly unsuccessful views were {val("zero_to_hit"):.2f} and {val("hit_to_zero"):.2f}, respectively.')
        lines.append('')
    g=get(a,'global')
    counts=[float(g['actions_fold_'+str(j)]) for j in range(4)]
    risk=next(r for r in p if r['mode']=='global' and r['budget_pct']=='25' and r['comparator']=='current')
    lose=[float(r['delta_f1']) for r in rows('voi_folds') if r['mode']=='global' and r['budget_pct']=='25' and r['subset']=='drop']
    assert len(lose)==4 and sum(counts)==160
    lines.extend([
       f'The global 25% queue allocated {", ".join(f"{u:g}" for u in counts)} actions to folds 0 through 3 across the four conditions. Uniform sampling would allocate 40 in expectation to each fold. At this budget, the F1 difference from ranking by estimated current no-hit risk was {float(risk["delta_f1"]):+.6f} (95% interval {float(risk["delta_f1_lo"]):+.6f} to {float(risk["delta_f1_hi"]):+.6f}). Dropping one fold at a time and reranking the remaining queue gave differences from random ranging from {min(lose):+.6f} to {max(lose):+.6f}. Fold-specific score scales and differences in case mix could both contribute to unequal selection. The allocation experiment does not separate them.',''])
    lines.extend([f'Against random allocation, the global 25% policy improved F1 for {win} species, reduced it for {loss} and tied for {88-win-loss}. These counts concern per-species expectations at the fixed panel quota. A deletion analysis in voi_folds.csv recomputes the queue for the remaining species.','',
        'The source tables are voi.csv, voi_paired.csv, events.csv, voi_selection.csv, voi_training.csv, voi_timing.csv and scores/voi_species.csv. The main risk comparator in the goal report is retrieval distance. Current no-hit risk is a separate comparator. The fixed historical order requires a separate archived predictor.'])
    (T/'voi_note.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':text()
