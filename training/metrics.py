import torch
import torch.nn.functional as F


def retrieval_metrics(
    audio_embeddings: torch.Tensor,
    image_embeddings: torch.Tensor,
    image_ids: torch.Tensor | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    if audio_embeddings.ndim != 2 or image_embeddings.ndim != 2:
        raise ValueError("Retrieval embeddings must have shape [batch, dim]")
    if audio_embeddings.shape != image_embeddings.shape:
        raise ValueError("Audio and image embeddings must have identical shapes")
    if audio_embeddings.size(0) == 0:
        raise ValueError("Retrieval metrics require at least one sample")
    if image_ids is None:
        image_ids = torch.arange(
            audio_embeddings.size(0), device=audio_embeddings.device
        )
    if image_ids.ndim != 1 or image_ids.size(0) != audio_embeddings.size(0):
        raise ValueError("image_ids must have one value per embedding")

    image_ids = image_ids.to(audio_embeddings.device)
    audio_embeddings = F.normalize(audio_embeddings, dim=-1)
    image_embeddings = F.normalize(image_embeddings, dim=-1)
    unique_image_ids, inverse_indices, counts = torch.unique(
        image_ids, sorted=True, return_inverse=True, return_counts=True
    )
    unique_image_embeddings = torch.zeros(
        (unique_image_ids.size(0), image_embeddings.size(1)),
        dtype=image_embeddings.dtype,
        device=image_embeddings.device,
    )
    unique_image_embeddings.index_add_(0, inverse_indices, image_embeddings)
    unique_image_embeddings = F.normalize(
        unique_image_embeddings / counts.to(image_embeddings.dtype)[:, None], dim=-1
    )

    similarity = audio_embeddings @ image_embeddings.T
    pair_positive_mask = image_ids[:, None] == image_ids[None, :]
    retrieval_directions = (
        (
            "a2i",
            audio_embeddings @ unique_image_embeddings.T,
            image_ids[:, None] == unique_image_ids[None, :],
        ),
        (
            "i2a",
            unique_image_embeddings @ audio_embeddings.T,
            unique_image_ids[:, None] == image_ids[None, :],
        ),
    )
    metrics: dict[str, float] = {}

    for direction, scores, positive_mask in retrieval_directions:
        ranked_positive = positive_mask.gather(
            1, scores.argsort(dim=1, descending=True)
        )
        ranks = ranked_positive.float().argmax(dim=1) + 1
        for k in ks:
            hits = ranked_positive[:, : min(k, ranked_positive.size(1))].any(dim=1)
            metrics[f"recall_{direction}@{k}"] = hits.float().mean().item()
        metrics[f"mrr_{direction}"] = (1.0 / ranks).mean().item()
        metrics[f"median_rank_{direction}"] = float(ranks.median().item())

    positive = similarity.diagonal()
    negative_mask = ~pair_positive_mask
    negatives = similarity.masked_select(negative_mask)
    metrics["positive_similarity"] = positive.mean().item()
    negative_mean = negatives.mean() if negatives.numel() else torch.zeros_like(
        positive.mean()
    )
    metrics["negative_similarity"] = negative_mean.item()
    metrics["similarity_gap"] = (positive.mean() - negative_mean).item()
    return metrics


def embedding_diagnostics(
    audio_embeddings: torch.Tensor, image_embeddings: torch.Tensor
) -> dict[str, float]:
    return {
        "audio_embedding_norm": audio_embeddings.norm(dim=-1).mean().item(),
        "image_embedding_norm": image_embeddings.norm(dim=-1).mean().item(),
    }
