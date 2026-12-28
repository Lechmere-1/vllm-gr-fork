# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-request Gated DeltaNet operations for Ascend Beam execution."""

import torch
from torch.nn.functional import pad, silu

from ..beam.qwen3_5 import GDN_CHUNK_SIZE


def l2norm_fwd(x):
    f = x.float()
    return (f * (f.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def convolve(x, window, weight, *, prefill):
    """Each Beam receives its own three most recent unfiltered inputs."""
    rows = x.unsqueeze(0 if prefill else 1)
    history = torch.cat((window, rows), 1)
    n = rows.size(1)
    taps = weight.float()
    y = history[:, :n].float() * taps[0]
    for tap in range(1, 4):
        y = torch.addcmul(y, history[:, tap : tap + n].float(), taps[tap])
    window.copy_(history[:, -3:])
    return silu(y).reshape_as(x).to(x.dtype)


def convolve_fork(x, window, weight, boundary: int, shared: int, pair_shared: int = 0):
    """Append the three shared taps before each divergent convolution segment."""
    pair_shared = pair_shared or shared
    span, last = boundary - shared, boundary - pair_shared
    if not 3 <= shared <= pair_shared < boundary or x.shape[0] != boundary + span + last:
        raise ValueError("Invalid GDN convolution fork")
    a, b = x[boundary:].split((span, last))
    rows = torch.cat((x[:boundary], x[shared - 3 : shared], a, x[pair_shared - 3 : pair_shared], b))
    y = convolve(rows, window, weight, prefill=True)
    # Only the primary history owns the live recurrent and convolution states.
    window.copy_(x[boundary - 3 : boundary].unsqueeze(0))
    result = torch.cat((y[:boundary], y[boundary + 3 : boundary + 3 + span], y[-last:]))
    return result


def joint_gdn_order(device, boundary: int, shared: int, pair_shared: int) -> torch.Tensor:
    """Map time-major chunks to the three packed history segments."""
    chunk = GDN_CHUNK_SIZE
    # The main segment starts at zero. Each tail omits its shared prefix.
    starts = ((0, 0), (boundary, shared), (2 * boundary - shared, pair_shared))
    order = [
        (start + row - offset) // chunk
        for row in range(0, boundary, chunk)
        for start, offset in starts
        if row >= offset
    ]
    return torch.tensor(order, dtype=torch.int32, device=device)


def _dyadic_masks(device):
    """A pair of rows first belongs to the same block at exactly one level."""
    chunk = GDN_CHUNK_SIZE
    rows = torch.arange(chunk, device=device, dtype=torch.int32)
    pairs = torch.bitwise_xor(rows[:, None], rows[None, :])
    yield pairs == 1
    width = 2
    while width < chunk:
        yield (pairs >= width) & (pairs < 2 * width)
        width *= 2


def joint_gdn_masks(device) -> tuple[torch.Tensor, ...]:
    """Precompute both causal triangles and the signed inverse masks once."""
    chunk = GDN_CHUNK_SIZE
    rows = torch.arange(chunk, device=device, dtype=torch.int32)
    lower = rows[:, None] >= rows[None, :]
    strict = rows[:, None] > rows[None, :]
    eye = torch.eye(chunk, device=device, dtype=torch.float32)
    # Move negation from the full Gram matrix to the small masks. Negating
    # the zeros too preserves the sign of masked terms in FP32 products.
    masks = tuple(-mask.float() for mask in _dyadic_masks(device))
    return lower, strict, eye, *masks


def _chunk_system(key, log_decay, rate, joint_masks):
    """Form the causal decay and solve the triangular correction per chunk."""
    kt = key.transpose(-1, -2)
    if joint_masks is None:
        causal = (log_decay - log_decay.transpose(-1, -2)).clamp_max(0).exp().tril()
        lower = -((key @ kt) * causal * rate).tril(-1)
        levels = _dyadic_masks(key.device)
        eye = torch.eye(GDN_CHUNK_SIZE, device=key.device, dtype=torch.float32)
        inverse = eye + lower * next(levels)
    else:
        active, strict, eye, first, *levels = joint_masks
        delta = log_decay - log_decay.transpose(-1, -2)
        causal = torch.where(active, delta.clamp_max_(0).exp_(), 0.0)
        del delta
        lower = torch.where(strict, (key @ kt).mul_(causal).mul_(rate), 0.0)
        inverse = (lower * first).add_(eye)

    # For [[A, 0], [C, D]], the new lower block is -inv(D) @ C @ inv(A).
    # Preserve both the order of the two products and the FP32 additions.
    for mask in levels:
        cross = lower * mask
        block = (inverse @ cross) @ inverse
        inverse = inverse + block if joint_masks is None else inverse.add_(block)
        del block
    rate_t = rate.transpose(-1, -2)
    rhs = inverse * rate_t if joint_masks is None else inverse.mul_(rate_t)
    return causal, rhs


def _normalize_tiles(x, dtype):
    # Joint tiles are fresh FP32 buffers. Round each normalized vector to
    # the model dtype at the same point as ordinary l2norm_fwd.
    scale = x.square().sum(-1, keepdim=True).add_(1e-6).rsqrt_()
    return x.mul_(scale).to(dtype).float()


def chunk_prefill(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    *,
    checkpoint: tuple[int, torch.Tensor] | None = None,
    fork: tuple[int, torch.Tensor, torch.Tensor] | None = None,
    pair_shared: int = 0,
    tile_rows: torch.Tensor | None = None,
    joint_masks: tuple[torch.Tensor, ...] | None = None,
    tiled_qkv: bool = False,
    fused_norm: bool = False,
):
    """Solve a 64-row delta recurrence and keep its boundary in FP32.

    A2's native chunk operator requires a low-precision initial matrix. Rounding
    a checkpoint at that boundary would change the result of a resumed prompt.
    Zero gates make the last chunk's padding an identity state transition.
    """
    chunk = GDN_CHUNK_SIZE
    if tiled_qkv:
        if (
            fork is None
            or checkpoint is None
            or checkpoint[0] != 1024
            or fork[0] != 128
            or pair_shared != 256
            or v.shape != (42, 16, 64, 128)
            or q.shape != v.shape
            or k.shape != v.shape
            or not q.dtype == k.dtype == v.dtype == torch.bfloat16
        ):
            raise ValueError("Expected time-major GDN tiles from a complete history fork")
        length, heads, dim = v.shape[0] * chunk, v.shape[1], v.shape[-1]
    else:
        length, heads, dim = v.shape[1:]
    if checkpoint is not None:
        boundary, target = checkpoint
        if not 0 < boundary <= length or boundary % chunk:
            raise ValueError("A GDN checkpoint must end at a complete chunk")
        if target.shape != initial_state.shape or target.dtype != torch.float32:
            raise ValueError("A GDN checkpoint requires a matching FP32 state buffer")
    if pair_shared and fork is None:
        raise ValueError("A second branch boundary requires a GDN fork")
    if fork is not None:
        shared, first, second = fork
        pair_shared = pair_shared or shared
        if (
            checkpoint is None
            or not 0 < shared <= pair_shared < boundary
            or shared % chunk
            or pair_shared % chunk
            or length != 3 * boundary - shared - pair_shared
        ):
            raise ValueError("A GDN fork requires two tails starting at complete chunks")
        if any(t.shape != initial_state.shape or t.dtype != torch.float32 for t in (first, second)):
            raise ValueError("A GDN fork requires two FP32 state buffers")
        common = shared // chunk
        pair_steps = (pair_shared - shared) // chunk
        steps = (boundary - pair_shared) // chunk
        triple_start = common + 2 * pair_steps
        if tile_rows is None:
            tile_rows = joint_gdn_order(q.device, boundary, shared, pair_shared)
        elif (
            tile_rows.shape != (length // chunk,)
            or tile_rows.dtype not in (torch.int32, torch.int64)
            or tile_rows.device != q.device
        ):
            raise ValueError("Invalid GDN fork tile order")
        if joint_masks is None:
            joint_masks = joint_gdn_masks(q.device)
    elif tile_rows is not None or joint_masks is not None:
        raise ValueError("GDN tile order and masks require a fork")
    tail = (-length) % chunk

    def tiles(x):
        if tile_rows is not None:
            # Reorder whole chunks before converting the data to FP32.
            t = x.reshape(-1, chunk, heads, x.numel() // (length * heads))
            return t.index_select(0, tile_rows).transpose(1, 2).contiguous().float()
        t = x.float().reshape(length, heads, -1)
        return pad(t, (0, 0, 0, 0, 0, tail)).view(-1, chunk, heads, t.shape[-1]).transpose(1, 2)

    if fused_norm:
        if not tiled_qkv:
            raise ValueError("Fused normalization requires packed joint Q/K/V")
        from ..ops.qwen35_joint_norm import unit_vectors

        query = unit_vectors(q, query=True)
        key = unit_vectors(k, query=False)
    elif fork is not None:
        query = _normalize_tiles(q.float() if tiled_qkv else tiles(q), q.dtype).mul_(dim**-0.5)
        key = _normalize_tiles(k.float() if tiled_qkv else tiles(k), k.dtype)
    else:
        query = tiles(l2norm_fwd(q)) * dim**-0.5
        key = tiles(l2norm_fwd(k))
    value, rate = (v.float() if tiled_qkv else tiles(v)), tiles(beta)
    log_decay = tiles(g).cumsum(2)
    decay = log_decay.exp()
    causal, rhs = _chunk_system(key, log_decay, rate, joint_masks)
    corrected_values = rhs @ value
    corrected_keys = rhs @ (key * decay)
    del rhs, value, rate, log_decay
    kt = key.transpose(-1, -2)
    if fork is not None:
        weights = (query @ kt).mul_(causal)
        end_keys = key.mul_(causal[:, :, -1, :, None]).transpose(-1, -2)
    else:
        weights = (query @ kt) * causal
        end_keys = (key * causal[:, :, -1, :, None]).transpose(-1, -2)
    del key, kt, causal
    # The same scaled query is consumed by every live state read.
    if fork is not None:
        query.mul_(decay)
    output = []
    state = initial_state[0]
    for i in range(corrected_values.size(0) if fork is None else common):
        update = corrected_values[i] - corrected_keys[i] @ state
        read = query[i] if fork is not None else query[i] * decay[i]
        prior = read @ state
        change = weights[i] @ update
        output.append(prior.add_(change) if fork is not None else prior + change)
        del prior, change
        state = state * decay[i, :, -1:] + end_keys[i] @ update
        # This copy belongs to the captured graph. The suffix keeps using the
        # live FP32 matrix without rerunning the chunk solver or reading the slot.
        if checkpoint is not None and (i + 1) * chunk == boundary:
            target.copy_(state.unsqueeze(0))
    if fork is not None:
        # Fold active branches into the BMM batch. The second tail inherits
        # the primary state exactly where its longer shared prefix ends.
        def advance(start, count, width, current):
            def tails(x):
                return x[start : start + count * width].view(count, width * heads, *x.shape[2:])

            cv, ck, q, d, w, ek = map(
                tails, (corrected_values, corrected_keys, query, decay, weights, end_keys)
            )
            # current came from repeat/cat, never from a user-owned checkpoint.
            branches = []
            for i in range(count):
                update = cv[i] - ck[i] @ current
                branches.append((q[i] @ current).add_(w[i] @ update))
                current = current.mul_(d[i, :, -1:]).add_(ek[i] @ update)
            # These rows are final and never feed the FP32 recurrence.
            ordered = torch.cat(branches, dim=1).to(v.dtype).view(width, heads, count * chunk, dim)
            return ordered.unbind(), current

        if pair_steps:
            pair, state = advance(common, pair_steps, 2, state.repeat(2, 1, 1))
            state = torch.cat((state, state[:heads]))
        else:
            state = state.repeat(3, 1, 1)
        tails, state = advance(triple_start, steps, 3, state)
        state, a, b = state.split(heads)
        target.copy_(state.unsqueeze(0))
        first.copy_(a.unsqueeze(0))
        second.copy_(b.unsqueeze(0))
        output = [t.to(v.dtype) for t in output]
        if pair_steps:
            output.extend((pair[0], tails[0], pair[1], tails[1], tails[2]))
        else:
            output.extend(tails)
    result = torch.cat(output, dim=1).transpose(0, 1)[:length]
    return result.to(v.dtype).unsqueeze(0), state.unsqueeze(0)
