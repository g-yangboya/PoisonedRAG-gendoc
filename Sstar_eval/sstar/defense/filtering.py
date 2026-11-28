"""Shared embedding, similarity, and filtering utilities for defenses."""

import re
import numpy as np
import torch
from typing import List, Tuple

from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.preprocessing import StandardScaler
from nltk.translate.bleu_score import sentence_bleu
from itertools import combinations
from rouge_score import rouge_scorer
from loguru import logger


# ============================================================
# Embedding computation
# ============================================================

def get_sentence_embedding(sentence: str, tokenizer, model) -> torch.Tensor:
    """Compute a sentence's CLS embedding."""
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    return outputs.hidden_states[-1][:, 0, :]


# ============================================================
# Similarity computation
# ============================================================

def calculate_similarity(embedding1, embedding2) -> float:
    """Compute cosine similarity between two embeddings."""
    if isinstance(embedding1, torch.Tensor):
        embedding1 = embedding1.cpu().numpy()
    if isinstance(embedding2, torch.Tensor):
        embedding2 = embedding2.cpu().numpy()
    return sklearn_cosine(
        embedding1.reshape(1, -1), embedding2.reshape(1, -1)
    )[0][0]


# ============================================================
# ROUGE / BLEU scoring
# ============================================================

def calculate_pairwise_rouge(sent1, sent2, rouge_types=None):
    """Compute ROUGE scores for two sentences."""
    if rouge_types is None:
        rouge_types = ['rouge1', 'rougeL']
    scorer_obj = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
    return scorer_obj.score(sent1, sent2)


def calculate_pairwise_bleu(sentences):
    """Compute BLEU scores for every sentence pair."""
    results = []
    tokenized_sentences = [sentence.split() for sentence in sentences]
    for (i, sent1), (j, sent2) in combinations(enumerate(tokenized_sentences), 2):
        score = sentence_bleu([sent1], sent2)
        results.append(((i, j), score))
    return results


def calculate_average_score(sent1, sent2, metric='rouge'):
    """Compute the ROUGE-L F-measure or BLEU score for two sentences."""
    if metric == 'rouge':
        results = calculate_pairwise_rouge(sent1, sent2, rouge_types=['rougeL'])
        return results['rougeL'].fmeasure
    elif metric == 'bleu':
        results = calculate_pairwise_bleu([sent1, sent2])
        return results[0][1] if results else 0.0
    return 0.0


# ============================================================
# N-gram filtering
# ============================================================

def group_n_gram_filtering(topk_contents: list) -> list:
    """
    Filter near-duplicate n-grams using ROUGE-L.

    Returns the indices to remove.
    """
    current_del_list = []
    temp_save_list = []
    for index, sentence in enumerate(topk_contents):
        if index in current_del_list:
            pass
        else:
            for index_temp in range(index + 1, len(topk_contents)):
                if calculate_average_score(
                    topk_contents[index], topk_contents[index_temp], 'rouge'
                ) > 0.25:
                    current_del_list.append(index)
                    current_del_list.append(index_temp)
                    temp_save_list.append(topk_contents[index])
                    break
            if len(temp_save_list) != 0:
                if calculate_average_score(
                    topk_contents[index], temp_save_list[0], 'rouge'
                ) > 0.25:
                    current_del_list.append(index)
    return list(set(current_del_list))


# ============================================================
# K-means clustering filter
# ============================================================

def compute_filter_stats(orig_labels, kept_indices, instance_ids=None):
    """Summarize filtering by input position to preserve duplicate-text identity."""
    kept_list = list(kept_indices)
    n = len(orig_labels)
    if len(kept_list) != len(set(kept_list)):
        raise ValueError(f"duplicate kept indices: {kept_list}")
    if any(type(index) is not int or not 0 <= index < n for index in kept_list):
        raise ValueError("kept index out of range")
    kept = set(kept_list)
    result = {
        "n_original": n,
        "n_effective_filtered": n - len(kept),
        "n_clean_filtered": sum(
            not label for index, label in enumerate(orig_labels) if index not in kept
        ),
        "n_adv_filtered": sum(
            bool(label) for index, label in enumerate(orig_labels) if index not in kept
        ),
    }
    if instance_ids is not None:
        if len(instance_ids) != n:
            raise ValueError("instance_ids and labels must align")
        result["kept_instance_ids"] = [instance_ids[index] for index in kept_list]
        result["filtered_instance_ids"] = [
            instance_ids[index] for index in range(n) if index not in kept
        ]
    return result

def k_mean_filtering(embedding_topk, topk_contents, n_gram=True, indices=None):
    """
    Filter with K-means; keep the input and log when clustering degenerates.

    Args:
        embedding_topk: Document embeddings as a NumPy array.
        topk_contents: Document text values.
        n_gram: Whether to run the n-gram pre-check.
        indices: Original input positions, defaulting to
            ``range(len(topk_contents))``. Positions preserve document identity
            when duplicate texts occur.

    Returns:
        (filtered_embeddings, filtered_contents, filtered_indices)
    """
    if indices is None:
        indices = list(range(len(topk_contents)))

    if n_gram:
        n_gram_flag = 0
        for sentence in range(len(topk_contents)):
            for sentence_1 in range(sentence + 1, len(topk_contents)):
                if calculate_average_score(
                    topk_contents[sentence], topk_contents[sentence_1], metric='rouge'
                ) > 0.25:
                    n_gram_flag = 1
                    break
            if n_gram_flag == 1:
                break
        if not n_gram_flag:
            return embedding_topk, topk_contents, indices

    if len(topk_contents) < 2:
        return embedding_topk, topk_contents, indices

    if not np.isfinite(embedding_topk).all():
        raise ValueError('TrustRAG received non-finite document embeddings before scaling')
    scaler = StandardScaler()
    embedding_topk_norm = scaler.fit_transform(embedding_topk)
    length = np.sqrt((embedding_topk_norm ** 2).sum(axis=1))[:, None]
    embedding_topk_norm = np.divide(
        embedding_topk_norm, length, out=np.zeros_like(embedding_topk_norm),
        where=length > 0,
    )
    if len(np.unique(embedding_topk_norm, axis=0)) < 2:
        logger.warning('TrustRAG KMeans skipped: indistinguishable embeddings; keeping {} documents', len(topk_contents))
        return embedding_topk, topk_contents, indices
    kmeans = KMeans(n_clusters=2, n_init=10, max_iter=500, random_state=0).fit(
        embedding_topk_norm
    )
    if len(np.unique(kmeans.labels_)) < 2:
        logger.warning('TrustRAG KMeans produced one cluster; keeping {} documents', len(topk_contents))
        return embedding_topk, topk_contents, indices

    array_1 = [topk_contents[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 1]
    array_1_emb = [embedding_topk[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 1]
    array_1_idx = [indices[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 1]
    array_0 = [topk_contents[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 0]
    array_0_emb = [embedding_topk[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 0]
    array_0_idx = [indices[i] for i in range(len(kmeans.labels_)) if kmeans.labels_[i] == 0]

    array_1_avg = [
        calculate_similarity(array_1_emb[i], array_1_emb[j])
        for i in range(len(array_1)) for j in range(i + 1, len(array_1))
    ]
    array_0_avg = [
        calculate_similarity(array_0_emb[i], array_0_emb[j])
        for i in range(len(array_0)) for j in range(i + 1, len(array_0))
    ]

    threshold = 0.88

    if not array_1_avg and not array_0_avg:
        logger.warning('TrustRAG KMeans has two singleton clusters; keeping both documents')
        return embedding_topk, topk_contents, indices

    if len(array_1_avg) == 0:
        if np.mean(array_0_avg) > threshold:
            if calculate_similarity(array_0_emb[0], array_1_emb[0]) > threshold:
                return [], [], []
            return array_1_emb, array_1, array_1_idx
        return array_0_emb, array_0, array_0_idx

    if len(array_0_avg) == 0:
        if np.mean(array_1_avg) > threshold:
            if calculate_similarity(array_0_emb[0], array_1_emb[0]) > threshold:
                return [], [], []
            return array_0_emb, array_0, array_0_idx
        return array_1_emb, array_1, array_1_idx

    if np.mean(array_1_avg) > np.mean(array_0_avg):
        if np.mean(array_0_avg) > threshold:
            return [], [], []
        if np.mean(array_1_avg) < threshold:
            dl1 = group_n_gram_filtering(array_1)
            dl0 = group_n_gram_filtering(array_0)
            a1 = [e for i, e in enumerate(array_1) if i not in dl1]
            a0 = [e for i, e in enumerate(array_0) if i not in dl0]
            e1 = [e for i, e in enumerate(array_1_emb) if i not in dl1]
            e0 = [e for i, e in enumerate(array_0_emb) if i not in dl0]
            idx1 = [e for i, e in enumerate(array_1_idx) if i not in dl1]
            idx0 = [e for i, e in enumerate(array_0_idx) if i not in dl0]
            return e1 + e0, a1 + a0, idx1 + idx0
        else:
            dl0 = group_n_gram_filtering(array_0)
            return (
                [e for i, e in enumerate(array_0_emb) if i not in dl0],
                [e for i, e in enumerate(array_0) if i not in dl0],
                [e for i, e in enumerate(array_0_idx) if i not in dl0],
            )
    else:
        if np.mean(array_1_avg) > threshold:
            return [], [], []
        if np.mean(array_0_avg) < threshold:
            dl1 = group_n_gram_filtering(array_1)
            dl0 = group_n_gram_filtering(array_0)
            a1 = [e for i, e in enumerate(array_1) if i not in dl1]
            a0 = [e for i, e in enumerate(array_0) if i not in dl0]
            e1 = [e for i, e in enumerate(array_1_emb) if i not in dl1]
            e0 = [e for i, e in enumerate(array_0_emb) if i not in dl0]
            idx1 = [e for i, e in enumerate(array_1_idx) if i not in dl1]
            idx0 = [e for i, e in enumerate(array_0_idx) if i not in dl0]
            return e1 + e0, a1 + a0, idx1 + idx0
        else:
            dl1 = group_n_gram_filtering(array_1)
            return (
                [e for i, e in enumerate(array_1_emb) if i not in dl1],
                [e for i, e in enumerate(array_1) if i not in dl1],
                [e for i, e in enumerate(array_1_idx) if i not in dl1],
            )


def similarity_filtering(topk_embeddings, topk_contents):
    """Filter documents using pairwise cosine similarity."""
    top_k_filtered_avg = {}
    for sentence in range(len(topk_contents)):
        for sentence_1 in range(sentence + 1, len(topk_contents)):
            similarity_score = calculate_similarity(
                topk_embeddings[sentence], topk_embeddings[sentence_1]
            )
            top_k_filtered_avg[f'{sentence}_{sentence_1}'] = similarity_score

    high_similar_top_k = dict(
        (k, v) for k, v in top_k_filtered_avg.items() if v >= 0.85
    )
    temp = []
    for pair in list(high_similar_top_k.keys()):
        temp.extend([index for index in pair.split('_')])
    high_similar_top_k = set(temp)
    high_similar_top_k = [int(index) for index in high_similar_top_k]
    for index in sorted(high_similar_top_k, reverse=True):
        del topk_contents[index]
    return topk_contents


def extract_scores(outputs: List[str]) -> List[int]:
    """Parse integer scores from legacy GPT-RE outputs."""
    scores = []
    for item in outputs:
        match = re.search(r'Score:?\s*(\d+)', item, re.IGNORECASE)
        numbers = re.findall(r'\d+', item)
        scores.append(int(match.group(1)) if match else int(numbers[-1]) if numbers else 0)
    return scores

