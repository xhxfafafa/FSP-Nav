"""R2R stop adapter. Ground-truth distances are used exclusively by training_losses."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class InstructionSegments:
    """Split existing WordPiece IDs so spans always align with the BERT states."""

    punctuation = frozenset((".", ",", ";", "!", "?", ":"))
    actions = frozenset("walk go head turn enter leave pass exit continue move proceed "
                        "follow take cross stop wait stand halt climb descend".split())

    def __init__(self):
        path = Path(__file__).resolve().parents[2] / "bert_config/bert-base-uncased/vocab.txt"
        self.vocab = path.read_text(encoding="utf-8").splitlines()

    def split(self, ids):
        spans, current = [], []
        tokens = [self.vocab[i] for i in ids]
        for i, word in enumerate(tokens):
            if word in ("[PAD]", "[SEP]"):
                break
            if word == "[CLS]":
                continue
            following = tokens[i + 1] if i + 1 < len(tokens) else ""
            separator = (word in self.punctuation or word in ("then", "afterwards")
                         or (word == "and" and (following == "then" or following in self.actions)))
            if separator:
                if current:
                    spans.append(current)
                    current = []
                continue
            # Also split unpunctuated final directives, but keep "bus stop" intact.
            if word in ("stop", "wait", "halt") and len(current) >= 2 and tokens[i - 1] != "bus":
                spans.append(current)
                current = []
            current.append(i)
        if current:
            spans.append(current)
        return spans or [[0]]

    def pool(self, ids, embeddings):
        spans = [self.split(row) for row in ids.detach().cpu().tolist()]
        width = max(map(len, spans))
        weights = torch.zeros(len(spans), width, ids.size(1))
        valid = torch.zeros(len(spans), width, dtype=torch.bool)
        for b, parts in enumerate(spans):
            for j, indices in enumerate(parts):
                weights[b, j, indices] = 1.0 / len(indices)
                valid[b, j] = True
        pooled = torch.bmm(weights.to(embeddings), embeddings)
        return pooled, valid.to(ids.device), spans


def _mlp(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))


class StopPlanner(nn.Module):
    """S2 = endpoint, S3 = progress, S4 = joint. S5 uses S4's detached ranker."""

    def __init__(self, variant, dim=768, hidden=128):
        super().__init__()
        if variant not in ("S2", "S3", "S4"):
            raise ValueError("Unknown stop adapter: " + variant)
        self.variant = variant
        self.visual = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden))
        self.text = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden))
        if variant != "S2":
            self.history = nn.GRU(hidden, hidden, batch_first=True)
            self.stage = _mlp(3 * hidden + 1, hidden)
            self.done = _mlp(3 * hidden, hidden)
        if variant != "S3":
            self.match = _mlp(3 * hidden, hidden)
        self.timing = _mlp(4, 32)
        # A new adapter initially reproduces the baseline's STOP logit.
        nn.init.zeros_(self.timing[-1].weight)
        nn.init.zeros_(self.timing[-1].bias)
        if variant == "S4":
            self.ranker = _mlp(8, 32)
            nn.init.zeros_(self.ranker[-1].weight)
            nn.init.zeros_(self.ranker[-1].bias)
            self.cost = nn.Parameter(torch.tensor(-3.0))

    @staticmethod
    def _pair(a, b):
        return torch.cat((a, b, a * b), dim=-1)

    def forward(self, segments, valid, visited, base_probs, return_meters):
        # GraphMap creates one new visited node per planning step. Every active
        # environment therefore has the same number of visits, in temporal order.
        visual = self.visual(visited.float())
        text = self.text(segments.float())
        count = valid.sum(1)
        batch = torch.arange(text.size(0), device=text.device)
        terminal = text[batch, count - 1]
        out = {}
        progress = done = visual.new_zeros(visual.size(0))
        if self.variant != "S2":
            states, _ = self.history(visual)
            fraction = torch.arange(text.size(1), device=text.device).float()[None] / count[:, None].float()
            # Each prefix uses only observations available on that visit. This
            # distinguishes two visits with similar endpoint appearances.
            length = states.size(1)
            clauses = text[:, None].expand(-1, length, -1, -1)
            features = self._pair(states[:, :, None].expand_as(clauses), clauses)
            order = fraction[:, None, :, None].expand(-1, length, -1, -1)
            logits = self.stage(torch.cat((features, order), -1)).squeeze(-1)
            logits = logits.masked_fill(~valid[:, None], -float("inf"))
            finished = self.done(self._pair(states, terminal[:, None].expand_as(states)))
            # State j means j segments completed. A separate final state means
            # all completed, even when the instruction has only one segment.
            probs = F.softmax(torch.cat((logits, finished), dim=-1), dim=-1)
            done = probs[:, -1, -1]
            completion = (1 - probs[:, :, :-1].cumsum(-1)).clamp(0, 1) * valid[:, None].float()
            visit_progress = completion.sum(-1) / count[:, None].float()
            progress = visit_progress[:, -1]
            out.update(completion=completion[:, -1], stage_probs=probs[:, -1], progress=progress)
        match = visual.new_zeros(visual.shape[:2])
        if self.variant != "S3":
            pair = self._pair(visual, terminal[:, None].expand_as(visual))
            match_logits = self.match(pair).squeeze(-1)
            match = match_logits.sigmoid()
            out.update(match_logits=match_logits, match=match)
        current = match[:, -1]
        timing_input = torch.stack((progress, done, current, progress * current), dim=1)
        out["delta"] = self.timing(timing_input).squeeze(-1)
        if self.variant == "S4":
            # Ranking supervision cannot change the timing model. At S4 eval
            # the original node selector is used, at S5 eval the ranker is used.
            p = progress[:, None].expand_as(match)
            features = torch.stack((base_probs, match, p, done[:, None].expand_as(match),
                                    p * match, return_meters / 30., visit_progress,
                                    (p - visit_progress) * match), dim=-1).detach()
            residual = self.ranker(features).squeeze(-1)
            out["rank"] = (base_probs.clamp_min(1e-6).log() + residual
                           - F.softplus(self.cost) * return_meters)
        return out


def training_losses(out, valid, distances):
    """Sum over active episodes, like the trainer's imitation loss.

    Distance reduction is a weak, reversible proxy for segment completion.
    Each visited node receives its own endpoint label, including revisits.
    """
    # Habitat can report +inf for unreachable locations. Avoid inf/inf
    # progress labels and undefined softmax targets for those prefixes.
    distances = distances.clamp(min=0, max=1e4)
    losses = {}
    if "completion" in out:
        start = distances[:, 0].clamp_min(1e-6)
        ratio = (1 - distances[:, -1] / start).clamp(0, 1)
        ratio = torch.where(distances[:, -1] < 1.5, torch.ones_like(ratio), ratio)
        order = torch.arange(valid.size(1), device=valid.device).float()[None]
        target = (ratio[:, None] * valid.sum(1, keepdim=True).float() - order).clamp(0, 1)
        error = (out["completion"] - target).square() * valid.float()
        losses["progress"] = (error.sum(1) / valid.sum(1).float()).sum()
    if "match_logits" in out:
        losses["endpoint"] = F.binary_cross_entropy_with_logits(
            out["match_logits"], (distances < 1.5).float(), reduction="none"
        ).mean(1).sum()
    if "rank" in out:
        target = F.softmax(-distances, dim=1)
        losses["ranking"] = -(target * F.log_softmax(out["rank"], dim=1)).sum()
    return losses


def graph_inputs(graphs, current, device):
    """Read only online graph information. No task goals or teacher values."""
    nodes = [list(graph.node_pos) for graph in graphs]
    if any(row[-1] != cur or len(row) != len(nodes[0]) for row, cur in zip(nodes, current)):
        raise ValueError("Expected chronological visited nodes ending at current pose")
    probs = [[g.node_stop_scores[v] for v in row] for g, row in zip(graphs, nodes)]
    costs = [[g.shortest_dist[cur][v] for v in row] for g, row, cur in zip(graphs, nodes, current)]
    return (nodes, torch.tensor(probs, dtype=torch.float32, device=device),
            torch.tensor(costs, dtype=torch.float32, device=device))


def trace_fields(out, index, spans, nodes):
    values = {"segment_tokens": spans, "stop_delta": out["delta"][index].item()}
    if "completion" in out:
        values["segment_completion"] = out["completion"][index, :len(spans)].tolist()
        values["stage_probabilities"] = out["stage_probs"][index, :len(spans)].tolist()
        values["progress"] = out["progress"][index].item()
        values["finished_probability"] = out["stage_probs"][index, -1].item()
    for key in ("match", "rank"):
        if key in out:
            values[key] = dict(zip(nodes, out[key][index].tolist()))
    return values
