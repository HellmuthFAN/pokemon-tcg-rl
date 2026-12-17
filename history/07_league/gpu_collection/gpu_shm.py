"""Shared-memory request/response slots between the collection workers and the
GPU inference server.

WHY NOT A QUEUE. A decision request is ~2.5 KB of numpy (the encoder bag's
index/value arrays dominate). Pickling that through a multiprocessing.Queue costs
tens of microseconds each way, and the whole point of the GPU path is to push
tens of thousands of decisions per second. Shared memory makes the payload a
memcpy and leaves only a flag write for synchronisation.

SLOT OWNERSHIP. Every in-flight game owns exactly ONE slot for the whole round --
slot index == the worker's game-slot index -- so there is no ring, no head/tail,
and no chance of a slot being recycled under an outstanding request. A game holds
at most one decision in flight by construction (it is suspended inside its own
generator until the answer arrives).

SYNCHRONISATION. One int32 state per slot:

    0 IDLE      worker owns it, nothing pending
    1 REQUEST   worker has finished writing the payload; server may read
    2 RESPONSE  server has finished writing the answer; worker may read

The writer always fills the payload FIRST and flips the state LAST, and the
reader only touches a payload after seeing the state it is waiting for. On x86-64
stores are not reordered with other stores, so the flag write cannot become
visible before the payload it advertises. (On a weakly-ordered target this would
need an explicit fence; noted here so a future port does not inherit a silent
bug.)

Both sides poll. Polling all 6x192 state words is one numpy read of ~4.6 KB, a
couple of microseconds -- far cheaper than the queue round-trip it replaces, and
the server has nothing else to do during collection anyway. Both loops back off
to a short sleep once they have been idle for a while, so an idle pool does not
spin a core at 100%.
"""
import os
from multiprocessing import shared_memory

import numpy as np

IDLE, REQUEST, RESPONSE = 0, 1, 2

# Per-row capacities. Measured on real v85 samples: encoder nnz mean 283 / max
# 411, decoder nnz max 123 at 15 action words. The caps below carry ~2.5x and
# ~4x margin respectively; an overflow is a hard error, never a silent drop (see
# ShmSlots.write_request).
ENC_ROW_CAP = int(os.environ.get("GPU_ENC_ROW_CAP", 1024))
DEC_ROW_CAP = int(os.environ.get("GPU_DEC_ROW_CAP", 4096))
# Action words per row. GROUP_CAP (128) is the trainer's own hard cap on distinct
# decoder groups, so nothing can exceed it.
W_CAP = int(os.environ.get("GPU_W_CAP", 128))

_FIELDS = [
    # name        dtype        per-slot shape
    ("state",     np.int32,    ()),
    ("meta",      np.int32,    (4,)),          # model_id, n_enc, n_dec, n_word
    ("enc_idx",   np.int32,    (ENC_ROW_CAP,)),
    ("enc_val",   np.float32,  (ENC_ROW_CAP,)),
    ("enc_off",   np.int32,    (None,)),       # filled in with n_words_encoder
    ("dec_idx",   np.int32,    (DEC_ROW_CAP,)),
    ("dec_val",   np.float32,  (DEC_ROW_CAP,)),
    ("dec_off",   np.int32,    (W_CAP,)),
    ("out",       np.float32,  (1 + W_CAP,)),  # [value, logits...]
]


def _attach_untracked(name):
    """Attach to an existing segment WITHOUT registering it with the POSIX
    resource tracker.

    LINUX-ONLY BUG THIS AVOIDS -- it does not exist on Windows, so it never
    showed up in any measurement here. On POSIX, multiprocessing's
    resource_tracker registers a shared_memory name in EVERY process that opens
    it, and unlinks anything still registered when that process exits. A pool
    worker that attaches and then finishes its round would therefore unlink the
    segment out from under the parent and the other five workers, mid-round,
    plus print "leaked shared_memory objects" warnings on every exit. Workers
    exit once per round, so this would fire from round 1 on a rented Linux box.

    track=False is the supported fix but only exists in Python 3.13+. Most
    vast.ai PyTorch images ship 3.10/3.11, so fall back to unregistering by hand
    -- which is what track=False does internally.
    """
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        shm = shared_memory.SharedMemory(name=name)
        if os.name != "nt":
            try:
                from multiprocessing import resource_tracker
                resource_tracker.unregister(f"/{name}", "shared_memory")
            except Exception:
                pass
        return shm


class ShmSlots:
    """A (n_workers, n_slots) grid of request/response slots over one shm block."""

    def __init__(self, n_workers, n_slots, n_words_enc, name=None, create=False):
        self.n_workers, self.n_slots, self.n_words_enc = n_workers, n_slots, n_words_enc
        shapes, nbytes, offs = {}, 0, {}
        for fname, dtype, shape in _FIELDS:
            shape = (n_words_enc,) if shape == (None,) else shape
            full = (n_workers, n_slots) + shape
            shapes[fname] = (dtype, full)
            itemsize = np.dtype(dtype).itemsize
            # 64-byte align each field so two fields never share a cache line --
            # the state array in particular is written by both sides.
            nbytes = (nbytes + 63) // 64 * 64
            offs[fname] = nbytes
            nbytes += int(np.prod(full)) * itemsize
        self.nbytes = nbytes
        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=nbytes)
            self.name = self.shm.name
        else:
            self.shm = _attach_untracked(name)
            self.name = name
        buf = self.shm.buf
        for fname, (dtype, full) in shapes.items():
            setattr(self, fname, np.ndarray(full, dtype=dtype,
                                            buffer=buf, offset=offs[fname]))
        if create:
            self.state[:] = IDLE

    # -- worker side ------------------------------------------------------
    def write_request(self, w, slot, model_id, sv_enc, sv_dec):
        n_enc, n_dec, n_word = len(sv_enc.index), len(sv_dec.index), len(sv_dec.offset)
        if n_enc > ENC_ROW_CAP or n_dec > DEC_ROW_CAP or n_word > W_CAP:
            raise RuntimeError(
                f"inference request exceeds a slot capacity: enc {n_enc}/{ENC_ROW_CAP} "
                f"dec {n_dec}/{DEC_ROW_CAP} words {n_word}/{W_CAP}. Raise "
                f"GPU_ENC_ROW_CAP / GPU_DEC_ROW_CAP / GPU_W_CAP.")
        self.enc_idx[w, slot, :n_enc] = sv_enc.index
        self.enc_val[w, slot, :n_enc] = sv_enc.value
        self.enc_off[w, slot] = sv_enc.offset
        self.dec_idx[w, slot, :n_dec] = sv_dec.index
        self.dec_val[w, slot, :n_dec] = sv_dec.value
        self.dec_off[w, slot, :n_word] = sv_dec.offset
        self.meta[w, slot] = (model_id, n_enc, n_dec, n_word)
        self.state[w, slot] = REQUEST          # published LAST -- see module docstring

    def read_response(self, w, slot):
        n_word = int(self.meta[w, slot, 3])
        out = self.out[w, slot]
        return float(out[0]), out[1:1 + n_word]

    # -- server side ------------------------------------------------------
    def pending(self):
        """(worker, slot) index arrays for every slot currently holding a request."""
        return np.nonzero(self.state == REQUEST)

    def publish(self, ws, ss, values, logits_rows):
        # The full padded width is written and the reader slices back to its own
        # n_word, so nothing has to be trimmed per row -- which keeps this a
        # couple of vectorised stores instead of a Python loop over the batch.
        # Logits past n_word are padding the reader never looks at.
        w = logits_rows.shape[1]
        self.out[ws, ss, 0] = values
        self.out[ws, ss, 1:1 + w] = logits_rows
        self.state[ws, ss] = RESPONSE          # published LAST

    def close(self, unlink=False):
        # Drop every numpy view before releasing the buffer: SharedMemory.close()
        # raises BufferError while an ndarray still exports it.
        for fname, _dtype, _shape in _FIELDS:
            if hasattr(self, fname):
                delattr(self, fname)
        try:
            self.shm.close()
            if unlink:
                self.shm.unlink()
        except Exception:
            pass
