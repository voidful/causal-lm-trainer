import re
import string
from collections import Counter
from statistics import mean

import editdistance as ed


def _normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        if len(text) > 1:
            return re.sub(r'\b(a|an|the)\b', ' ', text)
        else:
            return text

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _f1_score(prediction, ground_truth):
    if len(prediction) == 0:
        return 0
    prediction_tokens = _normalize_answer(prediction).split()
    ground_truth_tokens = _normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def cer_cal(groundtruth, hypothesis):
    err = 0
    tot = 0
    for p, t in zip(hypothesis, groundtruth):
        err += float(ed.eval(p.lower(), t.lower()))
        tot += len(t)
    if not tot:
        raise ValueError("error rate needs a non-empty reference")
    return err / tot


def wer_cal(groundtruth, hypothesis):
    err = 0
    tot = 0
    for p, t in zip(hypothesis, groundtruth):
        p = p.lower().split()
        t = t.lower().split()
        err += float(ed.eval(p, t))
        tot += len(t)
    if not tot:
        raise ValueError("error rate needs a non-empty reference")
    return err / tot


def compute_metrics_fn(predictions, labels, *, include_nlgeval=False):
    """Compare decoded predictions with one reference per example."""
    if not labels or len(predictions) != len(labels):
        raise ValueError("supply the same non-zero number of predictions and references")
    pairs = list(zip(predictions, labels))
    result = {
        "em": mean(float(_normalize_answer(p) == _normalize_answer(t)) for p, t in pairs),
        "f1": mean(1.0 if _normalize_answer(p) == _normalize_answer(t) else _f1_score(p, t)
                   for p, t in pairs),
        "cer": cer_cal(labels, predictions),
        "wer": wer_cal(labels, predictions),
    }
    if include_nlgeval:
        from nlgeval import NLGEval

        scorer = NLGEval(no_skipthoughts=True, no_glove=True, metrics_to_omit=["METEOR", "CIDEr"])
        result.update(scorer.compute_metrics(ref_list=[list(labels)], hyp_list=list(predictions)))
    return result
