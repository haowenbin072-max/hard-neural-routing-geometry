"""Task-adjoint transport for hard addresses; no labels and no scalar losses.

Forward value access is indexed. Dense leaf payloads are formed *only* in the
backward of those indexed operations. The sibling VJP is P_E[d * utility],
not a softmax, a forward value mixture, or a finite-replacement loss gradient.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor


def _temperature(value: float | Tensor, like: Tensor) -> Tensor:
    t = torch.as_tensor(value, device=like.device, dtype=like.dtype)
    if bool((t <= 0).any()):
        raise ValueError('temperature must be positive')
    if t.ndim == 1:
        t = t.reshape(-1, *([1] * (like.ndim - 1)))
    return t


def centered_gates(logits: Tensor, eligible: Tensor, temperature: float | Tensor) -> Tensor:
    safe = torch.where(eligible, logits, torch.zeros_like(logits))
    count = eligible.sum(-1, keepdim=True).clamp_min(1)
    mean = safe.sum(-1, keepdim=True) / count
    x = torch.where(eligible, safe - mean, torch.zeros_like(safe))
    return torch.sigmoid(x / _temperature(temperature, logits)) * eligible


def centered_credit(logits: Tensor, utility: Tensor, eligible: Tensor,
                    temperature: float | Tensor) -> Tensor:
    gates = centered_gates(logits, eligible, temperature)
    base = torch.where(eligible, utility * gates * (1 - gates) /
                       _temperature(temperature, logits), torch.zeros_like(logits))
    mean = base.sum(-1, keepdim=True) / eligible.sum(-1, keepdim=True).clamp_min(1)
    return torch.where(eligible, base - mean, torch.zeros_like(base))


def descendant_utilities(payload: Tensor, eligible: Tensor, *, nodes: int,
                         fanout: int) -> tuple[Tensor, Tensor]:
    """Mean over eligible logical descendants, in fixed logical reduction order."""
    u = payload.reshape(payload.shape[0], nodes, fanout, -1)
    e = eligible.reshape_as(u)
    count = e.sum(-1)
    mean = torch.where(e, u, torch.zeros_like(u)).sum(-1) / count.clamp_min(1)
    return mean, count > 0


@dataclass
class RoutingGroup:
    rows: Tensor
    permutation: Tensor  # physical -> local
    eligible: Tensor  # physical execution candidates
    hierarchy: tuple[int, ...]
    node_logits: tuple[Tensor, ...]  # [batch, nodes at level, siblings]
    visited_nodes: tuple[Tensor, ...]
    selected_children: tuple[Tensor, ...]
    local_leaf: Tensor
    aggregation: str = 'mean'
    path_only: bool = False


def node_credits(group: RoutingGroup, leaf_payload: Tensor, leaf_eligible: Tensor,
                 temperature: float | Tensor) -> tuple[Tensor, ...]:
    """Analytical router VJP; child utility is detached by the custom VJP caller.

    Every eligible node is included, including off-path nodes under ESD.
    Stage2H uses no additional depth/node normalization; only descendant means
    and the task loss batch reduction set the credit scale.
    Equal payloads/slopes, singleton branches and exact cancellation can give
    zero credit. Nonzero support is conditional, never an unconditional axiom.
    """
    logits = group.node_logits
    reps = None
    if group.aggregation == 'fsr':
        reps = [None] * len(logits)
        selected = torch.arange(leaf_payload.shape[1], device=leaf_payload.device)[None].expand_as(leaf_payload)
        for d in reversed(range(len(logits))):
            reps[d] = selected.reshape_as(logits[d]).long()
            selected = reps[d].gather(-1, logits[d].detach().argmax(-1, keepdim=True)).squeeze(-1)
    result = []
    for d, ell in enumerate(logits):
        u, eligible = descendant_utilities(leaf_payload, leaf_eligible,
                                            nodes=ell.shape[1], fanout=ell.shape[2])
        if reps is not None:
            masked = torch.where(leaf_eligible, leaf_payload, torch.zeros_like(leaf_payload))
            u = masked.gather(1, reps[d].reshape(len(ell), -1)).reshape_as(ell)
        q = centered_credit(ell, u, eligible, temperature)
        if group.path_only:
            # Preserve the Stage2 executed-edge-only negative control exactly.
            # It is NOT centered credit to all siblings of visited nodes.
            g = centered_gates(ell, eligible, temperature)
            selected_payload = leaf_payload.gather(1, group.local_leaf[:, None])
            q = torch.zeros_like(ell)
            chosen = torch.zeros_like(ell, dtype=torch.bool).scatter(
                -1, group.selected_children[d][:, None, None].expand(-1, ell.shape[1], 1), True)
            chosen = chosen & group.visited_nodes[d][:, :, None] & eligible
            q = torch.where(chosen, selected_payload[:, :, None] * g * (1 - g) /
                            _temperature(temperature, ell), q)
        result.append(q)
    return tuple(result)


class _LeafCredit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, eligible, temperature, *logits):
        ctx.group = group
        ctx.temperature = temperature
        ctx.save_for_backward(eligible, *logits)
        # A zero-valued, physical-leaf-shaped carrier, explicitly not leaf logits.
        return logits[0].new_zeros(group.permutation.shape)

    @staticmethod
    def backward(ctx, physical_payload):
        eligible, *logits = ctx.saved_tensors
        group = ctx.group
        inv = group.permutation.argsort(-1)
        k = group.node_logits[-1].shape[1] * group.node_logits[-1].shape[2]
        local_payload = physical_payload.detach().gather(1, inv)[:, :k]
        local_eligible = eligible.gather(1, inv)[:, :k]
        q = node_credits(group, local_payload, local_eligible, ctx.temperature)
        return None, None, None, *q


class _ReadPayload(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, carrier, index, valid, selected_credit):
        ctx.save_for_backward(values, index, selected_credit)
        selected = values.gather(1, index[:, None, None].expand(-1, 1, values.shape[-1])).squeeze(1)
        return torch.where(valid[:, None], selected, torch.zeros_like(selected))

    @staticmethod
    def backward(ctx, delta):
        values, index, selected = ctx.saved_tensors
        vg = torch.zeros_like(values)
        rows = torch.arange(len(values), device=values.device)
        vg[rows[selected], index[selected]] = delta[selected]
        payload = torch.einsum('bd,bsd->bs', delta, values)
        return vg, payload, None, None, None


class _ScatterPayload(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, replacement, carrier, index, applied, active):
        ctx.save_for_backward(values, replacement, index, applied, active)
        result = values.clone()
        rows = torch.arange(len(values), device=values.device)
        result[rows[applied], index[applied]] = replacement[applied]
        return result

    @staticmethod
    def backward(ctx, delta):
        values, replacement, index, applied, active = ctx.saved_tensors
        rows = torch.arange(len(values), device=values.device)
        vg = delta.clone()
        vg[rows[applied], index[applied]] = 0
        rg = torch.zeros_like(replacement)
        rg[applied] = delta[rows[applied], index[applied]]
        payload = torch.einsum('bsd,bsd->bs', delta, replacement[:, None] - values)
        return vg, rg, payload * active[:, None], None, None, None


@dataclass
class CounterfactualTransport:
    groups: tuple[RoutingGroup, ...]
    physical_hard: Tensor
    temperature: float

    def carrier(self, candidate: Tensor, temperature: float | Tensor | None = None) -> Tensor:
        output = torch.zeros_like(self.physical_hard)
        for group in self.groups:
            mask = candidate[group.rows] & group.eligible
            t = self.temperature if temperature is None else temperature
            if isinstance(t, Tensor) and t.ndim:
                t = t[group.rows]
            value = _LeafCredit.apply(group, mask, t, *group.node_logits)
            output = output.index_copy(0, group.rows, value)
        return output

    def read(self, slot_values, logits, index, forward_valid, temperature,
             candidate_valid=None, selected_credit_valid=None):
        candidate = (torch.ones_like(self.physical_hard, dtype=torch.bool)
                     if candidate_valid is None else candidate_valid)
        selected = forward_valid if selected_credit_valid is None else selected_credit_valid
        return _ReadPayload.apply(slot_values, self.carrier(candidate, temperature),
                                  index, forward_valid, selected)

    def scatter(self, slot_values, new_values, logits, index, applied, temperature,
                surrogate_active=None, candidate_applicable=None,
                selected_winner_counter_credit=None):
        active = applied if surrogate_active is None else surrogate_active
        candidate = (torch.ones_like(self.physical_hard, dtype=torch.bool)
                     if candidate_applicable is None else candidate_applicable)
        # D-style projection replaces the legacy winner-counter heuristic in
        # these variants. It does not change the validated mutation decision.
        return _ScatterPayload.apply(slot_values, new_values,
                                     self.carrier(candidate, temperature), index, applied, active)

    def code(self, candidate: Tensor, index: Tensor) -> Tensor:
        valid = candidate.gather(1, index[:, None])
        return self.physical_hard * valid + self.carrier(candidate)
