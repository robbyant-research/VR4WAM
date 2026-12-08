# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from typing import Iterator, Sized

import torch
from torch.utils.data import Sampler


class ResumableEpochSampler(Sampler[int]):
    def __init__(self, dataset: Sized, seed: int, batch_size: int, num_processes: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + self.epoch + self.epoch_offset)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()
        if self.epoch == 0 and self.resume_batch_offset > 0:
            sample_offset = self.resume_batch_offset * self.batch_size * self.num_processes
            indices = indices[sample_offset:]
        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)


_M64 = (1 << 64) - 1


def _mix64(z: int) -> int:
    """splitmix64 finalizer."""
    z = (z + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


class StreamPermutationSampler(ResumableEpochSampler):
    """``ResumableEpochSampler`` semantics with an O(1)-memory permutation.

    For datasets too large for ``torch.randperm`` (billions of windows): position k of an
    epoch maps through a seeded balanced Feistel network on [0, 2**bits) with cycle walking,
    a bijection of range(len(dataset)). The seed rule (seed + epoch + epoch_offset) and the
    epoch-0 resume skip are those of the parent; only the permutation differs.
    """

    rounds = 6

    def _keys(self):
        base = self.seed + self.epoch + self.epoch_offset
        return [_mix64((base << 8) + r) for r in range(self.rounds)]

    @staticmethod
    def _geometry(n: int):
        bits = max(2, (n - 1).bit_length())
        bits += bits % 2
        return bits // 2, (1 << (bits // 2)) - 1

    def index(self, position: int, keys=None) -> int:
        n = len(self.dataset)
        if not 0 <= position < n:
            raise IndexError(position)
        keys = self._keys() if keys is None else keys
        half, mask = self._geometry(n)
        x = position
        while True:
            left, right = x >> half, x & mask
            for key in keys:
                left, right = right, left ^ (_mix64(right ^ key) & mask)
            x = (left << half) | right
            if x < n:
                return x

    def __iter__(self) -> Iterator[int]:
        n = len(self.dataset)
        start = 0
        if self.epoch == 0 and self.resume_batch_offset > 0:
            start = min(n, self.resume_batch_offset * self.batch_size * self.num_processes)
        keys = self._keys()
        return (self.index(k, keys) for k in range(start, n))


TRAIN_SAMPLERS = {"resumable_epoch": ResumableEpochSampler, "stream_permutation": StreamPermutationSampler}
