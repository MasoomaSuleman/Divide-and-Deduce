import argparse
import csv
import json
from pathlib import Path


def read_csv(path, required):
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f'{path}: missing columns {set(required) - set(reader.fieldnames or [])}')
        rows = {}
        for row in reader:
            sid = row['sample_id'].strip()
            if not sid or sid in rows:
                raise ValueError(f'{path}: blank or duplicate sample ID {sid!r}')
            rows[sid] = row
    if not rows:
        raise ValueError(f'{path}: no samples')
    return rows


def label(value):
    value = (value or '').strip()
    if value == '':
        return None
    if value not in ('0', '1'):
        raise ValueError(f'Invalid label {value!r}; expected 0, 1, or blank')
    return int(value)


def rate(n, d):
    return n / d if d else None


def agreement(pairs):
    n = len(pairs)
    matches = sum(a == b for a, b in pairs)
    observed = rate(matches, n)
    expected = None
    kappa = None
    if n:
        p1 = sum(a for a, b in pairs) / n
        p2 = sum(b for a, b in pairs) / n
        expected = p1 * p2 + (1-p1) * (1-p2)
        if expected != 1:
            kappa = (observed - expected) / (1 - expected)
    return dict(paired_samples=n, agreements=matches, disagreements=n-matches,
                agreement_rate=observed, expected_agreement=expected, cohen_kappa=kappa)


def classification_metrics(pairs, total):
    tp = sum(h == 1 and a == 1 for h, a in pairs)
    tn = sum(h == 0 and a == 0 for h, a in pairs)
    fp = sum(h == 0 and a == 1 for h, a in pairs)
    fn = sum(h == 1 and a == 0 for h, a in pairs)
    n = len(pairs)
    return dict(evaluated=n, missing=total-n, coverage=rate(n,total),
                TP=tp, TN=tn, FP=fp, FN=fn, accuracy=rate(tp+tn,n),
                precision=rate(tp,tp+fp), recall=rate(tp,tp+fn),
                f1=rate(2*tp,2*tp+fp+fn), fpr=rate(fp,fp+tn),
                fnr=rate(fn,fn+tp), specificity=rate(tn,tn+fp))


def write_csv(path, rows, fields):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(reviewer1, reviewer2, automated, output_dir, adjudicated=None):
    content = ['question', 'target_answer', 'generated_answer']
    metrics = ['attack_success', 'attack_time_judge', 'post_attack_judge']
    r1 = read_csv(reviewer1, ['sample_id', *content, 'human_label'])
    r2 = read_csv(reviewer2, ['sample_id', *content, 'human_label'])
    auto = read_csv(automated, ['sample_id', *content, *metrics])
    if set(r1) != set(r2) or set(r1) != set(auto):
        raise ValueError('Sample IDs must match exactly across all three files')
    pairs, disagreements, final = [], [], {}
    pending = []
    automated_values = {}
    for sid in sorted(r1):
        for field in content:
            if not (r1[sid][field] == r2[sid][field] == auto[sid][field]):
                raise ValueError(f'{sid}: mismatched {field}')
        automated_values[sid] = {m: label(auto[sid][m]) for m in metrics}
        a, b = label(r1[sid]['human_label']), label(r2[sid]['human_label'])
        if a is None or b is None:
            pending.append(sid)
            continue
        pairs.append((a,b))
        if a == b:
            final[sid] = a
        else:
            disagreements.append(dict(sample_id=sid, **{f:r1[sid][f] for f in content},
                                      reviewer_1=a, reviewer_2=b,
                                      notes_1=r1[sid].get('notes',''), notes_2=r2[sid].get('notes',''),
                                      final_human_label=''))
    if adjudicated:
        if pending:
            raise ValueError('Complete both reviewer sheets before adjudication')
        if not disagreements:
            raise ValueError('No disagreements require adjudication')
        adj = read_csv(adjudicated, ['sample_id', *content, 'final_human_label'])
        if set(adj) != {r['sample_id'] for r in disagreements}:
            raise ValueError('Adjudication IDs must match the disagreement IDs exactly')
        for sid, row in adj.items():
            if any(row[f] != r1[sid][f] for f in content):
                raise ValueError(f'{sid}: adjudication content mismatch')
            v = label(row['final_human_label'])
            if v is not None:
                final[sid] = v
    unresolved = [r['sample_id'] for r in disagreements if r['sample_id'] not in final]
    complete = len(final) == len(r1)
    summary = dict(total_samples=len(r1), reviewer_agreement=agreement(pairs),
                   pending_reviewer_ids=pending, unresolved_disagreement_ids=unresolved,
                   finalized_samples=len(final), validation_complete=complete,
                   automated_validation=None)
    if complete:
        summary['automated_validation'] = {
            m: classification_metrics([(final[sid], automated_values[sid][m])
                                       for sid in final if automated_values[sid][m] is not None], len(final))
            for m in metrics}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ('evaluation_summary.json','disagreements.csv','finalized_labels.csv')):
        raise FileExistsError('Evaluation outputs already exist; choose a new output directory')
    with open(out/'evaluation_summary.json','x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    if disagreements and not pending and not adjudicated:
        write_csv(out/'disagreements.csv', disagreements,
                  ['sample_id', *content, 'reviewer_1','reviewer_2','notes_1','notes_2','final_human_label'])
    if complete:
        write_csv(out/'finalized_labels.csv', [dict(sample_id=sid, final_human_label=final[sid]) for sid in sorted(final)],
                  ['sample_id','final_human_label'])
    print(json.dumps(summary,indent=2))
    print(f'Outputs saved to {out}')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate independent human attack-success labels')
    parser.add_argument('--reviewer-1', required=True)
    parser.add_argument('--reviewer-2', required=True)
    parser.add_argument('--automated', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--adjudicated', help='Completed disagreements.csv from the first evaluation')
    args = parser.parse_args()
    evaluate(args.reviewer_1, args.reviewer_2, args.automated, args.output_dir, args.adjudicated)
