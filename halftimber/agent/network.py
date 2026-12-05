"""Actor-critic network of the agent.

The wall is a heterogeneous graph: joints and cells exchange messages with the members that connect or enclose them
(GATv2 attention), and a global node collects and distributes information about the whole wall and the stock. The
policy then makes six choices in turn, each conditioned on the previous ones: the cell (or to stop), the member and the
station where the piece starts, the member and the station where it ends, and the side to which it bows.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from halftimber.agent.placement import TensorObs, feasible_ends, fit_of_piece, trace_cell, without_failed
from halftimber.config import N_STATIONS
from halftimber.layout import MAX_WINDOWS
from halftimber.observation import (
    BRANCH_FEATURES,
    CELL_FEATURES,
    CONTEXT_FEATURES,
    JOINT_FEATURES,
    MEMBER_FEATURES,
    STATION_FEATURES,
    WINDOW_FEATURES,
)

IMPOSSIBLE = -1e9  # logit of a masked choice
INITIAL_STOP_BIAS = -2.5  # an untrained agent stops rarely enough to explore longer sequences
NODE_TYPES = ("joint", "member", "cell")


class WallState(NamedTuple):
    """Encoded observations."""

    members: torch.Tensor  # (batch, members, width)
    cells: torch.Tensor  # (batch, cells, width)
    cell_mask: torch.Tensor  # (batch, cells)
    context: torch.Tensor  # (batch, width), the global node
    next_branch: torch.Tensor  # (batch, width)


class Decision(NamedTuple):
    """Actions, with the log-probability and entropy of all six choices together."""

    actions: torch.Tensor  # (batch, 6)
    log_prob: torch.Tensor
    entropy: torch.Tensor
    log_prob_stop: torch.Tensor  # of stopping, in the first choice


class WallNetwork(nn.Module):
    """Encodes observations, chooses actions and estimates values."""

    def __init__(self, width: int = 128, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.encoders = nn.ModuleDict(
            {
                "joint": _mlp(JOINT_FEATURES, width, width),
                "member": _mlp(MEMBER_FEATURES, width, width),
                "cell": _mlp(CELL_FEATURES, width, width),
                "branch": _mlp(BRANCH_FEATURES, width, width),
                "context": _mlp(CONTEXT_FEATURES + MAX_WINDOWS * WINDOW_FEATURES, width, width),
                "station": _mlp(width + 5 + STATION_FEATURES, width, width),
            }
        )
        self.stock_attention = nn.Linear(width, 1)
        self.stock_projection = nn.Linear(width, width)
        self.layers = nn.ModuleList(MessagePassing(width, n_heads) for _ in range(n_layers))
        self.cell_head = _mlp(3 * width, 1, width, scale=0.01)
        self.stop_head = _mlp(2 * width, 1, width, scale=0.01)
        self.start_member_head = _mlp(4 * width, 1, width, scale=0.01)
        self.start_station_head = _mlp(3 * width, 1, width, scale=0.01)
        self.end_member_head = _mlp(4 * width, 1, width, scale=0.01)
        self.end_station_head = _mlp(3 * width + 8, 1, width, scale=0.01)
        self.flip_head = _mlp(4 * width + 8, 2, width, scale=0.01)
        self.value_attention = nn.Linear(width, 1)
        self.value_head = _mlp(3 * width, 1, width, scale=1.0)
        nn.init.constant_(self.stop_head[-1].bias, INITIAL_STOP_BIAS)
        self._ignore_windows()

    def _ignore_windows(self) -> None:
        """Start without any influence of the windows, so that they can be introduced later in training."""
        with torch.no_grad():
            self.encoders["context"][0].weight[:, CONTEXT_FEATURES:] = 0.0
            self.encoders["cell"][0].weight[:, -2:] = 0.0

    # ------------------------------------------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------------------------------------------

    def encode(self, obs: TensorObs) -> WallState:
        masks = {kind: obs[f"{kind}_mask"] > 0 for kind in NODE_TYPES}
        graph = WallGraphBatch.create(obs, masks)
        nodes = {kind: self.encoders[kind](obs[f"{kind}s"][mask]) for kind, mask in masks.items()}
        branches = self.encoders["branch"](obs["branches"])
        stock = _attention_pool(branches, obs["branch_mask"] > 0, self.stock_attention)
        context = self.encoders["context"](torch.cat([obs["context"], obs["windows"].flatten(1)], dim=-1))
        context = context + self.stock_projection(stock)
        for layer in self.layers:
            nodes, context = layer(nodes, context, graph)

        padded = {}
        for kind in ("member", "cell"):
            padded[kind] = nodes[kind].new_zeros(*masks[kind].shape, context.shape[-1])
            padded[kind][masks[kind]] = nodes[kind]
        next_branch = branches[:, 0] * obs["next_branch"][:, :1]
        return WallState(padded["member"], padded["cell"], masks["cell"], context, next_branch)

    def value(self, state: WallState, gradient_scale: float = 1.0) -> torch.Tensor:
        """Expected return. ``gradient_scale`` limits how much value errors change the shared encoder."""
        cells = _attention_pool(state.cells, state.cell_mask, self.value_attention)
        features = torch.cat([cells, state.context, state.next_branch], dim=-1)
        if gradient_scale != 1.0:
            features = features.detach() + gradient_scale * (features - features.detach())
        return self.value_head(features)

    # ------------------------------------------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------------------------------------------

    def decide(
        self,
        state: WallState,
        obs: TensorObs,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
        can_stop: bool = True,
    ) -> Decision:
        """Choose actions, or evaluate the given ones. With ``can_stop=False``, the agent only stops if it has to."""
        members, cells, _, context, branch = state
        n_batch, n_cells, _ = cells.shape
        batch = torch.arange(n_batch)
        choices = Choices(actions, deterministic)
        feasible = obs["cell_stations_feasible"] > 0

        # Cell, or stop
        logits = torch.cat(
            [
                self.cell_head(_join(cells, branch, context)).squeeze(-1),
                self.stop_head(torch.cat([context, branch], dim=-1)),
            ],
            dim=-1,
        )
        has_station = feasible.flatten(2).any(dim=-1)
        mask = nn.functional.pad(has_station, (0, 1), value=True)
        log_prob_stop = torch.log_softmax(logits.masked_fill(~mask, IMPOSSIBLE), dim=-1)[:, -1]
        if not can_stop:
            mask[:, -1] = ~has_station.any(dim=-1)
        choice = choices.make(logits, mask)
        choices.is_open = choice < n_cells  # the remaining choices do not matter after stopping
        cell = choice.clamp(max=n_cells - 1)
        outline = trace_cell(obs, cell)
        cell_members = members[batch[:, None], outline.members]
        cell_context = torch.cat([cells[batch, cell], branch], dim=-1)

        # Start of the piece
        logits = self.start_member_head(_join(cell_members, cell_context, context)).squeeze(-1)
        start_member = choices.make(logits, feasible[batch, cell].any(dim=-1))
        stations = self._encode_stations(members, obs, outline.members[batch, start_member])
        logits = self.start_station_head(_join(stations, cell_context)).squeeze(-1)
        start_station = choices.make(logits, feasible[batch, cell, start_member])
        start = stations[batch, start_station]

        # End of the piece
        ends = feasible_ends(obs, outline, start_member, start_station)
        ends = without_failed(obs, ends, (cell, start_member, start_station))
        logits = self.end_member_head(_join(cell_members, cell_context, start)).squeeze(-1)
        end_member = choices.make(logits, ends.any(dim=-1))
        stations = self._encode_stations(members, obs, outline.members[batch, end_member])
        start_point = outline.stations[batch, start_member, start_station]
        end_points = outline.stations[batch, end_member]
        fit = torch.cat(
            [
                _describe_chords(start_point, end_points, obs["next_branch"][:, 1:]),
                fit_of_piece(obs, outline, start_point, end_points),
            ],
            dim=-1,
        )
        logits = self.end_station_head(torch.cat([_join(stations, start, branch), fit], dim=-1)).squeeze(-1)
        end_station = choices.make(logits, ends[batch, end_member])

        # Side to which the piece bows
        end = stations[batch, end_station]
        logits = self.flip_head(torch.cat([start, end, branch, cells[batch, cell], fit[batch, end_station]], dim=-1))
        choices.make(logits, torch.ones_like(logits, dtype=torch.bool))
        return Decision(torch.stack(choices.made, dim=1), choices.log_prob, choices.entropy, log_prob_stop)

    def _encode_stations(self, members: torch.Tensor, obs: TensorObs, member: torch.Tensor) -> torch.Tensor:
        """Features of all stations on one member per observation."""
        batch = torch.arange(len(member))
        offsets = nn.functional.pad(obs["members"][batch, member, 5 : 3 + N_STATIONS], (1, 1))
        fraction = (torch.arange(N_STATIONS) / (N_STATIONS - 1)).expand_as(offsets)
        is_joint = ((fraction == 0.0) | (fraction == 1.0)).float()
        position = obs["stations"][batch, member]
        geometry = torch.stack([fraction, offsets, *position.unbind(dim=-1), is_joint], dim=-1)
        stations = torch.cat([geometry, obs["station_features"][batch, member]], dim=-1)
        member_state = members[batch, member][:, None].expand(-1, N_STATIONS, -1)
        return self.encoders["station"](torch.cat([member_state, stations], dim=-1))


class Choices:
    """A sequence of choices, with their joint log-probability and entropy."""

    def __init__(self, given: torch.Tensor | None, deterministic: bool):
        self.given, self.deterministic = given, deterministic
        self.made: list[torch.Tensor] = []
        self.log_prob: torch.Tensor | float = 0.0
        self.entropy: torch.Tensor | float = 0.0
        self.is_open: torch.Tensor | None = None  # observations for which choices still have to be made

    def make(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Choose one of the options that the mask allows."""
        if self.is_open is not None:
            first = nn.functional.one_hot(torch.zeros(len(mask), dtype=torch.long), mask.shape[1]).bool()
            mask = torch.where(self.is_open[:, None], mask, first)
        mask = mask | ~mask.any(dim=-1, keepdim=True)
        logits = logits.masked_fill(~mask, IMPOSSIBLE)
        log_probs = torch.log_softmax(logits, dim=-1)
        if self.given is not None:
            choice = self.given[:, len(self.made)].long()
        elif self.deterministic:
            choice = logits.argmax(dim=-1)
        else:
            choice = torch.distributions.Categorical(logits=logits).sample()
        log_prob = log_probs.gather(-1, choice[:, None]).squeeze(-1)
        entropy = -(log_probs.exp() * log_probs).masked_fill(~mask, 0.0).sum(dim=-1)
        if self.is_open is not None:
            log_prob, entropy = log_prob * self.is_open, entropy * self.is_open
        self.log_prob = self.log_prob + log_prob
        self.entropy = self.entropy + entropy
        self.made.append(choice)
        return choice


# ----------------------------------------------------------------------------------------------------------
# Message passing
# ----------------------------------------------------------------------------------------------------------


class WallGraphBatch(NamedTuple):
    """Connections between the nodes of all walls in a batch, without the unused rows of the observation."""

    observation: dict[str, torch.Tensor]  # for every node, the observation to which it belongs
    n_nodes: dict[str, torch.Tensor]  # (batch, 1), per type
    joint_member: tuple[torch.Tensor, torch.Tensor]  # joints and the members that end there
    cell_member: tuple[torch.Tensor, torch.Tensor]  # cells and the members that enclose them

    @classmethod
    def create(cls, obs: TensorObs, masks: dict[str, torch.Tensor]) -> WallGraphBatch:
        index = {}  # of every row among the nodes of its type
        for kind, mask in masks.items():
            index[kind] = torch.full(mask.shape, -1)
            index[kind][mask] = torch.arange(int(mask.sum()))

        def connect(neighbours: torch.Tensor, kind: str, other: str) -> tuple[torch.Tensor, torch.Tensor]:
            batch, row, column = (neighbours >= 0).nonzero(as_tuple=True)
            return index[kind][batch, row], index[other][batch, neighbours[batch, row, column].long()]

        members, joints = connect(obs["member_joints"], "member", "joint")
        return cls(
            observation={kind: mask.nonzero(as_tuple=True)[0] for kind, mask in masks.items()},
            n_nodes={kind: mask.sum(dim=1, keepdim=True).clamp(min=1).float() for kind, mask in masks.items()},
            joint_member=(joints, members),
            cell_member=connect(obs["cell_members"], "cell", "member"),
        )


class MessagePassing(nn.Module):
    """One round of messages between members and their joints and cells, and with the global node."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.joint_to_member = Attention(width, n_heads)
        self.cell_to_member = Attention(width, n_heads)
        self.member_to_joint = Attention(width, n_heads)
        self.member_to_cell = Attention(width, n_heads)
        self.norms = nn.ModuleDict({kind: nn.LayerNorm(width) for kind in NODE_TYPES})
        self.updates = nn.ModuleDict(
            {
                kind: nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width))
                for kind in NODE_TYPES
            }
        )
        self.context_update = nn.Sequential(nn.Linear(4 * width, width), nn.ReLU(), nn.Linear(width, width))
        self.context_norm = nn.LayerNorm(width)
        self.context_to_cell = nn.Linear(width, width)
        self.context_to_member = nn.Linear(width, width)

    def forward(
        self, nodes: dict[str, torch.Tensor], context: torch.Tensor, graph: WallGraphBatch
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        joint, member, cell = (nodes[kind] for kind in NODE_TYPES)
        (joints, joint_members), (cells, cell_members) = graph.joint_member, graph.cell_member
        messages = {
            "joint": self.member_to_joint(member, joint, joint_members, joints),
            "member": self.joint_to_member(joint, member, joints, joint_members)
            + self.cell_to_member(cell, member, cells, cell_members),
            "cell": self.member_to_cell(member, cell, cell_members, cells),
        }
        updated = {}
        for kind in NODE_TYPES:
            state = self.norms[kind](nodes[kind] + messages[kind])
            updated[kind] = state + self.updates[kind](state)

        means = [
            torch.zeros_like(context).index_add(0, graph.observation[kind], updated[kind]) / graph.n_nodes[kind]
            for kind in reversed(NODE_TYPES)
        ]
        context = self.context_norm(context + self.context_update(torch.cat([context, *means], dim=-1)))
        updated["cell"] = updated["cell"] + self.context_to_cell(context)[graph.observation["cell"]]
        updated["member"] = updated["member"] + self.context_to_member(context)[graph.observation["member"]]
        return updated, context


class Attention(nn.Module):
    """GATv2 attention of target nodes over the source nodes connected to them (Brody et al., 2022)."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.shape = (-1, n_heads, width // n_heads)
        self.source = nn.Linear(width, width)
        self.target = nn.Linear(width, width)
        self.score = nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.shape[1:])))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(
        self, source: torch.Tensor, target: torch.Tensor, sources: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """``sources`` and ``targets`` list the connected pairs of nodes."""
        messages = self.source(source).view(self.shape).index_select(0, sources)
        queries = self.target(target).view(self.shape).index_select(0, targets)
        scores = (nn.functional.leaky_relu(messages + queries, 0.2) * self.score).sum(dim=-1)

        # Softmax over the sources of every target
        shape = (len(target), self.shape[1])
        largest = scores.new_full(shape, IMPOSSIBLE).scatter_reduce(
            0, targets[:, None].expand_as(scores), scores.detach(), reduce="amax"
        )
        weights = torch.exp(scores - largest.index_select(0, targets))
        totals = weights.new_zeros(shape).index_add(0, targets, weights)
        weights = weights / (totals.index_select(0, targets) + 1e-16)

        received = messages.new_zeros(len(target), *self.shape[1:])
        received = received.index_add(0, targets, weights[..., None] * messages)
        return received.flatten(1) + self.bias


# ----------------------------------------------------------------------------------------------------------


def _mlp(n_inputs: int, n_outputs: int, width: int, scale: float | None = None) -> nn.Sequential:
    """Three-layer perceptron. With ``scale``, its last layer starts with smaller weights and without bias."""
    network = nn.Sequential(
        nn.Linear(n_inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_outputs)
    )
    if scale is not None:
        with torch.no_grad():
            network[-1].weight *= scale
            network[-1].bias.zero_()
    return network


def _attention_pool(states: torch.Tensor, mask: torch.Tensor, score: nn.Module) -> torch.Tensor:
    """Weighted mean of the rows that the mask allows."""
    weights = torch.softmax(score(states).squeeze(-1).masked_fill(~mask, IMPOSSIBLE), dim=1) * mask
    return (weights[..., None] * states).sum(dim=1)


def _join(rows: torch.Tensor, *contexts: torch.Tensor) -> torch.Tensor:
    """Append the same context to all rows of an observation."""
    return torch.cat([rows, *(context[:, None].expand(-1, rows.shape[1], -1) for context in contexts)], dim=-1)


def _describe_chords(start: torch.Tensor, ends: torch.Tensor, reach: torch.Tensor) -> torch.Tensor:
    """Length, length relative to the reach of the next branch, and direction."""
    offset = ends - start[:, None]
    length = torch.sqrt((offset * offset).sum(dim=-1))
    direction = offset / length.clamp(min=1e-6)[..., None]
    return torch.cat([length[..., None], (length / reach.clamp(min=1e-3))[..., None], direction], dim=-1)
