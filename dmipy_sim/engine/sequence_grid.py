"""The one rule every forward engine reads: which steps a sequence grid plays, and which state belongs to sample i.

A :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence` grid of ``n_t`` samples on ``dt`` spans
``(n_t - 1) * dt``: sample ``j`` sits at the instant ``j * dt`` and its gradient is held over the step
``[j * dt, (j + 1) * dt)`` for ``j = 0 .. n_t - 2``; the grid's last sample sits at the end and is held over
NOTHING. The grid therefore plays ``n_t - 1`` steps, whatever the readout. The state at sample ``i`` is the
state after step ``i - 1`` (sample 0 is the initial condition, which no played step emits), and the state
after the last played step is the state at the grid's last sample. A readout at sample ``i`` reads the state
at sample ``i``.

This is the sequence convention dmipy-replay's replay kernel states ("``n_t`` samples at ``dt = TE / (n_t - 1)``,
the readout at ``n_t - 1`` acting over nothing": an acquisition of ``TE`` relaxes and accrues contact over
``TE``, not over ``TE + dt``), and it is what ``bloch._sequence_inputs`` already did for prepared sequences
(``G[:, :-1]``, readout shifted by one) -- now for every sequence, with no second path. Every forward engine
in this package reads the rule from :func:`played_steps`.
"""
from __future__ import annotations

__all__ = ["played_steps"]


def played_steps(waveform):
    """``(seq, n_played, readout, echo_steps)``: the steps ``waveform``'s grid plays and the scan output each
    readout sample reads.

    ``seq`` is the sequence behind ``waveform`` (a scheme wraps one as ``.waveform``). ``n_played`` is the
    number of played steps: ``n_t - 1`` for a grid of ``n_t`` samples -- the samples ``0 .. n_t - 2``, each
    held over one step of ``seq.dt``; the grid's last sample is held over nothing. ``readout`` is the stated
    readout, in the grid's own sample indices, unchanged. ``echo_steps`` is the scan output index each
    readout sample reads -- sample ``i`` reads output ``i - 1``, the state after step ``i - 1`` -- or ``None``
    when the readout is the grid's last sample alone, whose state is the final carry after ``n_played``
    steps.

    A readout at sample 0 is refused by name: the state at the grid's first instant is the initial condition,
    which no played step emits.
    """
    seq = waveform.waveform if hasattr(waveform, 'waveform') else waveform
    readout = tuple(int(i) for i in seq.readout)
    if any(i == 0 for i in readout):
        raise ValueError(
            f"readout sample 0 is the grid's first instant: the state there is the initial condition, which no "
            f"played step emits (sample i is the state after step i - 1). Readout {list(readout)} must start at "
            f"sample 1 or later.")
    n_played = int(seq.G.shape[1]) - 1       # the grid's last sample is held over nothing
    shifted = tuple(i - 1 for i in readout)   # sample i reads the scan output of step i - 1
    echo_steps = None if shifted == (n_played - 1,) else list(shifted)
    return seq, n_played, readout, echo_steps
