"""The forward vector-Bloch oracle (B1 / RF, single pass).

``_simulate_bloch`` is the integrator ``ReplayPack.replay_bloch`` and the MT tier are admitted against; nothing
exports it. Alongside the scalar ``cos(phi)`` oracle (``engine._fused``), it carries each
walker's full magnetization vector ``M = (Mx, My, Mz)`` through the *actual*
sequence operators in a single forward ``jax.lax.scan`` -- no trajectory storage,
no replay.  Each step applies, in order:

  * the diffusive move + boundary reflection (the same walk as ``core.simulate``);
  * RF pulses (``rf_events``): a Rodrigues rotation about the in-plane B1 axis.  A
    finite pulse is spread over its real duration as partial rotations, so the free
    precession acting between them makes off-resonant / imperfect flips EMERGE;
  * free precession: the PHYSICAL gradient phase ``d phi = gamma * G(t).r(t) * dt``
    rotates ``Mxy`` about z, plus an optional global off-resonance. A finite RF
    pulse's carrier (``offset_hz``) advances B1 from its starting phase.
  * relaxation: ``Mxy *= exp(-dt/T2)`` and ``Mz -> M0 + (Mz - M0) exp(-dt/T1)``
    (proper longitudinal recovery toward equilibrium).

Spin echoes and CPMG refocusing are EMERGENT: the 180 rotation conjugates the
accumulated phase, so the echo forms by itself -- there is no ``eps_P`` sign, no
coherence gate, no pathway enumeration.  **Pass the PHYSICAL (same-sign-lobe)
gradient** (``ScannerSequence.G``); the RF rotations do the refocusing, so the
bipolar/effective convention must NOT be used here.

Scope: B1 + relaxation + gradient, single forward pass.  No susceptibility and no
replay (both deliberately out of scope for this public engine).  A magnetization-
transfer bound pool blends onto this same per-step update in later work.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
from dmipy_sim._lazy_jax import jax, jnp

from dmipy_replay.replay.bloch import _rf_increment
from ..geometry._boundary import bind_probability, dwell_left, dwell_scale

from dmipy_analytic.constants import GAMMA
from dmipy_replay.acquisition.rf import RFSchedule, rf_carrier_phase
from .gpu import gpu_available
from ..run import Run
from dmipy_replay.replay.bloch import _build_crusher

_log = logging.getLogger("dmipy_sim.engine.bloch")
from dmipy_replay.acquisition.waveforms import band_hz
from .physics import resolve_sub_steps, _warn_if_step_outruns_the_lookup, seed_walkers, pair_step
from .core import walk_compiler_options
from .sequence_grid import played_steps


# ── per-step RF rotation (Rodrigues about the in-plane B1 axis) ──────────────────
def _sequence_inputs(waveform, geometry):
    """The sequence behind ``waveform`` (a scheme wraps one as ``.waveform``), its PLAYED gradient in the
    substrate frame, its step, and the echo samples to read (``None`` when the readout is the grid's last
    sample, whose state is the final carry).

    Reads the one rule of :func:`dmipy_sim.engine.sequence_grid.played_steps`: a grid of ``n_t`` samples spans
    ``(n_t - 1) * dt`` and plays ``n_t - 1`` steps -- the samples ``0 .. n_t - 2``, each held over one step;
    the grid's last sample is held over nothing. The state at sample ``i`` is the state after step ``i - 1``,
    so readout sample ``i`` reads the scan output ``i - 1``. This holds for every sequence, with or without a
    preparation time -- it is what the prepared branch did (``G[:, :-1]``, readout shifted by one), now
    unconditionally.
    """
    seq, n_played, _readout, echo_steps = played_steps(waveform)
    G = np.asarray(seq.G, dtype=np.float64)[:, :n_played]     # the played samples; the grid's last sample is held over nothing
    _orient_R = geometry._orient_R
    if _orient_R is not None:
        G = G @ np.asarray(_orient_R, dtype=np.float64)
    return seq, G, float(seq.dt), echo_steps


def _build_rf_schedule(rf_events, dt, n_t):
    """Rasterise ``rf_events`` onto the ``n_t``-step grid.

    Returns per-step arrays ``(dflip, axis, carrier, unwind)``: the incremental
    flip, its B1 axis, the phase accrued in the rotating frame, and the return
    to the original frame at the pulse end (all in radians). A finite pulse (``duration_s`` > 0) is
    centred on its nominal time ``t_s`` and spread over ``round(duration_s/dt)``
    steps with the flip split evenly, or by its envelope; a pulse whose window begins before 0 is refused by name
    (``rf_pulse_starts_before_sequence``) with the nearest valid pulse, the same one centred at half its length;
    ``duration_s = 0`` is the instantaneous hard-pulse limit (one step).  Distinct
    pulses are not expected to overlap a step.

    Of a finite pulse that runs past the last step only the steps on the grid are played, and the frame returns at the
    last of them: the state is the one a longer sequence has at that step. A pulse that begins after the end is refused;
    a hard pulse beginning exactly at the grid's last sample (the sample held over nothing -- the readout instant
    when the readout sits at the grid's end) is refused by name (``rf_pulse_at_readout``) rather than moved onto
    the last played step, and a finite pulse beginning there plays no step -- nothing of it fits inside the
    acquisition.
    """
    dflip = np.zeros(n_t, dtype=np.float64)
    axis = np.zeros(n_t, dtype=np.float64)
    carrier = np.zeros(n_t, dtype=np.float64)
    unwind = np.zeros(n_t, dtype=np.float64)
    for e in RFSchedule(rf_events):
        nsub = max(1, int(round(e.duration_s / dt))) if e.duration_s > 0.0 else 1
        if e.duration_s > 0.0 and e.t_s - e.duration_s / 2.0 < -1e-9 * dt:
            raise ValueError(
                f"rf_pulse_starts_before_sequence: the finite pulse {e.label!r} centred at t_s = {e.t_s:.6g} s with "
                f"duration_s = {e.duration_s:.6g} s begins at {e.t_s - e.duration_s / 2.0:.6g} s, before the sequence "
                f"starts at 0. Centre it at t_s = {e.duration_s / 2.0:.6g} s (half its length) or later, "
                f"and move what follows it by as much. For a sequence built with SequenceTiming, "
                f"state t_prep = {e.duration_s / 2.0:.6g} s or more.")
        if e.duration_s > 0.0:
            # The first step comes from the pulse's start. The centre of a pulse of odd length lies on half a step, where
            # rounding it would move the pulse by a whole step with the last digit of ``t_s``. A tie takes the later step.
            i_start = max(0, int(np.floor(e.t_s / dt - nsub / 2 + 0.5 + 1e-6)))
        else:
            i_start = int(round(e.t_s / dt))
        if i_start > n_t:
            raise ValueError(f"RF event at t = {e.t_s:.6g} s begins after the sequence's end at {n_t * dt:.6g} s")
        if e.duration_s <= 0.0 and i_start == n_t:
            # A hard pulse beginning exactly at the grid's last sample would act over the sample that is held over
            # nothing; clamping it onto the last played step would move it a whole step early. Refuse it by name.
            raise ValueError(
                f"rf_pulse_at_readout: the hard pulse {e.label!r} at t_s = {e.t_s:.6g} s begins exactly at the "
                f"grid's last sample (t = {n_t * dt:.6g} s), which is held over nothing -- the readout instant when "
                f"the readout sits at the grid's end. Move it one sample earlier (t_s = {(n_t - 1) * dt:.6g} s) or "
                f"later, past the grid's end.")
        dflips, axes = e.flip_split(nsub)                      # even, or by the pulse's envelope
        played = min(nsub, n_t - i_start) if e.duration_s > 0.0 else 1
        for j in range(played):
            i = min(i_start + j, n_t - 1)
            dflip[i] += dflips[j]
            axis[i] = axes[j]
        if played > 0 and e.duration_s > 0.0 and e.offset_hz != 0.0:
            end = e.duration_s
            edges = np.linspace(0.0, end, nsub + 1)
            # Keep the last in-pulse interval separate from the endpoint jump:
            # MT applies RF and rotating-frame precession together on sub-steps.
            edges[-1] = np.nextafter(end, 0.0)
            steps = i_start + np.arange(played)
            carrier[steps] += rf_carrier_phase(e.offset_hz, 0.0, end, edges[:played], edges[1:played + 1])
            unwind[steps[-1]] += rf_carrier_phase(e.offset_hz, 0.0, end, edges[played], end)
    return dflip, axis, carrier, unwind


def _read_bloch_echoes(xy_seq, echo_steps, carrier, unwind):
    """Read the ensemble signal in the water frame, including inside an RF pulse."""
    echoes = jnp.mean(xy_seq, axis=0)[jnp.asarray(echo_steps, dtype=int)]
    phase = -np.cumsum(carrier + unwind)[echo_steps]
    return np.asarray(echoes.T) * np.exp(1j * phase).astype(echoes.dtype)


def _make_bloch_step_fn(geometry, D, dt, T2, T1, M0, off_resonance_hz, rho=0.0,
                        field_fn=None, sub_steps=None, f_band=None):
    """Per-timestep forward Bloch scan body (per walker; M is (n_meas, 3)).

    Carry ``(r, M, key, u_crush)``; ``u_crush`` is the walker's fixed macroscopic
    voxel coordinate in [0,1), used only inside crusher windows (0 otherwise).
    ``rho`` (m/s) is the transverse surface relaxivity: at each wall contact ``Mxy``
    is attenuated by ``exp((rho/D) * dlog)`` with ``dlog`` the boundary local time
    (rho/D=1 channel) -- the walk is unchanged, so rho=0 keeps the plain path exact.
    ``field_fn`` (optional) maps the walker position ``r -> ΔBz`` (Tesla): a
    susceptibility-induced off-resonance field, added to the z-precession as
    ``gamma * ΔBz(r) * dt`` -- refocused by the sequence's own 180 pulse.  None keeps
    the plain path exact.
    """
    gamma_dt = jnp.float32(GAMMA * dt)
    E2 = jnp.float32(np.exp(-dt / T2)) if T2 is not None else jnp.float32(1.0)
    E1 = jnp.float32(np.exp(-dt / T1)) if T1 is not None else jnp.float32(1.0)
    M0f = jnp.float32(M0)
    global_carrier = jnp.float32(2.0 * np.pi * float(off_resonance_hz) * dt)
    rho_over_D = jnp.float32(rho / D)
    has_surf = rho > 0.0 and geometry.has_walls
    counting = bool(geometry.count_walls)

    def _work0():
        zero = jnp.int32(0)
        return (zero if counting else None, zero if counting else None, zero)

    def _work_add(w, hit):
        exh = w[2] + hit.exhausted.astype(jnp.int32)
        if not counting:
            return (None, None, exh)
        n = hit.n_hits if hit.n_hits is not None else jnp.int32(0)
        return (w[0] + n, w[1] + hit.crossed.astype(jnp.int32), exh)
    has_perm = geometry.permeability is not None and float(geometry.permeability) > 0.0 and geometry.supports_permeability

    def _apply(r_new, phi_grad, surf, M, rf_dflip, rf_axis, rf_carrier, crush_rate, uc,
               phi_field=None):
        """RF rotation, then free-precession + relaxation (shared across walk variants).

        ``phi_grad`` (n_meas,) is the gradient phase accumulated over the step; the other
        carriers — global off-resonance, pulse carrier, the emergent voxel-scale crusher
        (a per-walker macroscopic phase that dephases the transverse residual while leaving
        the longitudinally-stored magnetisation untouched), and an optional susceptibility
        field — are added here at the dt grid."""
        M = _rf_increment(M.T, rf_dflip, rf_axis, xp=jnp).T   # RF rotation (0 -> identity)
        dphi = phi_grad + global_carrier + rf_carrier + crush_rate * uc     # (n_meas,)
        if phi_field is not None:
            dphi = dphi + phi_field                         # accumulated per sub-step by the caller
        elif field_fn is not None:
            dphi = dphi + gamma_dt * field_fn(r_new)        # susceptibility off-resonance
        c, s = jnp.cos(dphi), jnp.sin(dphi)
        Mx = (c * M[:, 0] - s * M[:, 1]) * E2 * surf
        My = (s * M[:, 0] + c * M[:, 1]) * E2 * surf
        Mz = M0f + (M[:, 2] - M0f) * E1                     # recover toward equilibrium
        return jnp.stack([Mx, My, Mz], axis=1), (Mx + 1j * My)

    if has_perm:
        # Membrane crossing (Powles) is step-size sensitive, so the permeable walk takes
        # resolve_sub_steps' count within each waveform dt; the gradient phase accumulates
        # per fine sub-step. Same crossing physics as the scalar core.simulate walk, now
        # carried on the vector-Bloch M -- so a longitudinally-stored pool that EXCHANGES
        # across membranes during a mixing time is modelled correctly (e.g. FEXI).
        interact = geometry.interact               # absorbs a geometry that also reports crossing / refusal
        n_sub = resolve_sub_steps(geometry, float(D), dt, surface=rho > 0.0, override=sub_steps, f_band=f_band)
        table = geometry.permeability_table
        if table is not None and len(table.breakpoints):
            raise NotImplementedError(
                f"the vector-Bloch walk takes a permeability constant in time; {type(geometry).__name__}'s varies at "
                f"{list(np.asarray(table.breakpoints))} s. A permeability over time is walked by walk / _walk_geometry "
                f"and simulate's scalar walk")
        from .physics import membrane_kappa
        kappa_over_D = membrane_kappa(geometry, float(D), dt / n_sub)[0](None)    # one number, or one per object
        _warn_if_step_outruns_the_lookup(geometry, float(D), dt, n_sub, 'Bloch walk')
        step_len_sub = jnp.float32(np.sqrt(6.0 * D * dt / n_sub))
        gamma_dt_sub = jnp.float32(GAMMA * dt / n_sub)

        def step_fn(carry, inputs):
            r, M, key, uc, work = carry                     # r:(3,)  M:(n_meas,3)  uc:()
            g_t, rf_dflip, rf_axis, rf_carrier, crush_rate = inputs

            def _sub(c, _):
                r, phi, logw, key, work = c
                key, sk_step, sk_perm = jax.random.split(key, 3)
                unit = pair_step(sk_step)
                hit = interact(r, unit * step_len_sub, kappa_over_D=kappa_over_D,
                               rho_over_D=rho_over_D, key=sk_perm)
                r_new, dlog_w = hit.r, hit.dlog_w                # dlog_w already scaled by rho/D
                phi_new = phi + gamma_dt_sub * (g_t @ r_new)    # (n_meas,)
                return (r_new, phi_new, logw + dlog_w, key, _work_add(work, hit)), None

            init = (r, jnp.zeros(M.shape[0], jnp.float32), jnp.float32(0.0), key, work)
            (r_new, phi_grad, logw, key, work), _ = jax.lax.scan(_sub, init, None, length=n_sub)
            surf = jnp.exp(logw)                            # transverse wall attenuation (1 if rho=0)
            M_new, xy = _apply(r_new, phi_grad, surf, M, rf_dflip, rf_axis, rf_carrier,
                               crush_rate, uc)
            return (r_new, M_new, key, uc, work), xy

        step_fn.n_sub = n_sub
        step_fn.work0 = _work0
        return step_fn

    n_sub = resolve_sub_steps(geometry, float(D), dt, surface=has_surf, override=sub_steps, f_band=f_band)
    _warn_if_step_outruns_the_lookup(geometry, float(D), dt, n_sub, 'Bloch walk')
    step_len_sub = jnp.float32(np.sqrt(6.0 * D * dt / n_sub))
    gamma_dt_sub = jnp.float32(GAMMA * dt / n_sub)

    interact = geometry.interact
    rho_unit = jnp.float32(1.0) if has_surf else jnp.float32(0.0)

    def step_fn(carry, inputs):
        r, M, key, uc, work = carry                         # r:(3,)  M:(n_meas,3)  uc:()
        g_t, rf_dflip, rf_axis, rf_carrier, crush_rate = inputs   # g_t:(n_meas,3)

        def _sub(c, _):
            r, phi, phi_f, logw, key, work = c
            key, subkey = jax.random.split(key)
            unit = pair_step(subkey)
            # `interact` at rho/D = 1 (the unit local time, scaled below) or 0: the same function as the
            # wrappers it replaces, and the WallHit carries the work
            hit = interact(r, unit * step_len_sub, rho_over_D=rho_unit)
            r_new, dlog = hit.r, hit.dlog_w
            phi_f_new = (phi_f + gamma_dt_sub * field_fn(r_new)
                         if field_fn is not None else phi_f)
            return (r_new, phi + gamma_dt_sub * (g_t @ r_new), phi_f_new,
                    logw + dlog, key, _work_add(work, hit)), None

        init = (r, jnp.zeros(M.shape[0], jnp.float32), jnp.float32(0.0), jnp.float32(0.0), key, work)
        (r_new, phi_grad, phi_field, logw, key, work), _ = jax.lax.scan(_sub, init, None, length=n_sub)
        # rho/D applied to the SUMMED local time, matching the single-step form exactly
        surf = jnp.exp(rho_over_D * logw) if has_surf else jnp.float32(1.0)
        M_new, xy = _apply(r_new, phi_grad, surf, M, rf_dflip, rf_axis, rf_carrier, crush_rate, uc,
                           phi_field=(phi_field if field_fn is not None else None))
        return (r_new, M_new, key, uc, work), xy

    step_fn.n_sub = n_sub
    step_fn.work0 = _work0
    return step_fn




def _simulate_bloch(n_walkers, diffusivity, waveform, geometry, *,
                   T2=None, T1=None, M0=1.0, off_resonance_hz=0.0, seed=0, r0=None,
                   return_mz=False, surface_relaxivity=0.0,
                   kappa_MT=0.0, dwell_time=0.0, T2_bound=1e-5, T1_bound=1.0,
                   off_resonance_bound=0.0, sub_steps=None, return_bound_frac=False,
                   equilibrate_binding="burnin", susceptibility=None, require_gpu=None):
    """Forward vector-Bloch signal of a :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence`:
    its PHYSICAL gradient ``G``, its RF schedule ``rf`` (each pulse a Rodrigues rotation about its B1 axis;
    ``duration_s = 0`` an instantaneous hard pulse, ``offset_hz`` an off-resonance carrier), its emergent
    voxel-scale ``crusher``, and its ``readout``: the signal at the last sample, or at every echo of a train.
    Every signal is stated in one frame, the one turning at the scanner's reference frequency, inside a pulse too.

    Parameters
    ----------
    n_walkers, diffusivity, waveform, geometry : as ``engine.core.simulate`` (``waveform`` is the
        ``ScannerSequence`` or any object with a ``.waveform``).
    T2, T1 : float or None
        Relaxation times (s).  None disables that channel (factor 1).
    M0 : float
        Equilibrium longitudinal magnetization (per walker; uniform here).
    off_resonance_hz : float
        Global spin off-resonance (Hz) applied every step (a voxel B0 offset).
    return_mz : bool
        Also return the final walker-mean ``Mz`` (n_meas,).
    equilibrate_binding : {'burnin', 'fast', 'off'}
        (MT only, ``kappa_MT > 0``.)  How to reach the thermal-equilibrium bound-pool
        occupancy ``k_f/(k_f+k_r)`` BEFORE the sequence -- the macromolecular pool exists
        before the pulse, so an all-free start under-fills it and biases the transfer
        whenever ``1/k_f`` is not ``<<`` the sequence duration.  ``'burnin'`` (the
        default when MT is on) runs an adaptive RF-off burn-in until the occupancy plateaus
        (geometry-agnostic).  ``'fast'`` seeds the equilibrium occupancy directly (mid-air,
        no walk) -- allowed only when it is provably position-invariant (no gradient, or an
        MR-dark bound pool) with a known S/V, else it is a ValueError that says why.
        ``'off'`` starts every walker in the free pool: the initial condition of an oracle that
        excites the free pool alone, or of a sequence whose own burn-in block equilibrates it.
    sub_steps : int, optional
        Fine sub-steps per waveform step; pins the count :func:`dmipy_sim.engine.physics.resolve_sub_steps`
        otherwise chooses from the geometry's length scales (the same dispatch the scalar engine
        uses). A mesh needs more than one: a sub-step longer than the collision-lookup cell crosses
        triangles that were never gathered as candidates, and the runtime guard warns when the
        resulting step outruns the lookup.
    r0 : array-like of shape (n_walkers, 3), optional
        Explicit start positions in metres, in the geometry's own frame.  Default:
        ``geometry.init_positions(n, key)``, which seeds the pool the geometry declares. Starts that
        contradict the declared pool are refused by name before the walk (see :func:`simulate`'s ``r0``);
        a fibre bundle's extra-axonal water is the OUTER surface built with ``pool="extra"``, not an
        intra-declared surface given outside starts.
        See :func:`dmipy_sim.geometry.initial_positions`.

    Returns
    -------
    signals : (n_meas,) complex        walker-mean ``Mx + i My`` at the last step
        (or ``(n_meas, n_echo)`` when the readout is a multi-echo train), optionally with
        ``Mz`` appended when ``return_mz``.
    """
    with Run("simulate_bloch", params=dict(n_walkers=n_walkers, diffusivity=diffusivity, geometry=type(geometry).__name__)) as run:
        from ..spec.build import as_geometry
        geometry = as_geometry(geometry)  # a SubstrateSpec or a Geometry
        if geometry.carries_tube and geometry.tubes_overlap():
            raise NotImplementedError(
                f"_simulate_bloch: the tubes of this {type(geometry).__name__} overlap, and an interior walker keeps to the tube "
                f"it started in, which this forward engine does not carry (walk it with _walk_geometry or simulate)")
        if require_gpu and not gpu_available():
            raise RuntimeError("_simulate_bloch(require_gpu=True) but no CUDA device is "
                               "visible to JAX.")

        # Magnetization transfer: dispatch to the fused walk+Bloch path (binding at the
        # walls during the walk, bound-pool relaxation blended in).  kappa_MT == 0 keeps
        # the plain forward path below byte-identical.
        if kappa_MT > 0.0:
            return _simulate_bloch_mt(
                n_walkers, diffusivity, waveform, geometry,
                T2=T2, T1=T1, M0=M0, off_resonance_hz=off_resonance_hz, seed=seed, r0=r0,
                return_mz=return_mz, surface_relaxivity=surface_relaxivity,
                kappa_MT=kappa_MT, dwell_time=dwell_time, T2_bound=T2_bound,
                T1_bound=T1_bound, off_resonance_bound=off_resonance_bound,
                sub_steps=sub_steps, return_bound_frac=return_bound_frac,
                equilibrate_binding=equilibrate_binding, susceptibility=susceptibility)

        seq, G, dt, echo_steps = _sequence_inputs(waveform, geometry)
        n_meas, n_t, _ = G.shape

        dflip, axis, carrier, unwind = _build_rf_schedule(seq.rf, dt, n_t)
        crush_rate, has_crush = _build_crusher(seq.crusher, dt, n_t)
        G_scan = jnp.asarray(np.transpose(G, (1, 0, 2)), dtype=jnp.float32)   # (n_t,n_meas,3)
        scan_inputs = (G_scan,
                       jnp.asarray(dflip, dtype=jnp.float32),
                       jnp.asarray(axis, dtype=jnp.float32),
                       jnp.asarray(carrier + unwind, dtype=jnp.float32),
                       jnp.asarray(crush_rate, dtype=jnp.float32))

        # the crusher's per-walker macro coordinate is an independent stream off the master key
        master_key, r0, walker_keys, _ = seed_walkers(geometry, n_walkers, seed, r0)   # r0 (n_walkers, 3)
        if has_crush:
            uw = jax.random.uniform(jax.random.fold_in(master_key, 0xC0FFEE), (n_walkers,),
                                    dtype=jnp.float32)
        else:
            uw = jnp.zeros((n_walkers,), dtype=jnp.float32)

        field_fn = None
        if susceptibility is not None:
            field_fn = (susceptibility.delta_bz_fn()
                        if hasattr(susceptibility, "delta_bz_fn") else susceptibility)
        step_fn = _make_bloch_step_fn(geometry, float(diffusivity), dt,
                                      T2, T1, float(M0), float(off_resonance_hz),
                                      rho=float(surface_relaxivity), field_fn=field_fn,
                                      sub_steps=sub_steps, f_band=band_hz(G, dt))
        M_init = jnp.zeros((n_meas, 3), dtype=jnp.float32).at[:, 2].set(jnp.float32(M0))

        want_echo = echo_steps is not None

        def simulate_walker(r0_w, key_w, uw_w):
            (r_f, M_f, _, _, work_w), xy_seq = jax.lax.scan(
                step_fn, (r0_w, M_init, key_w, uw_w, step_fn.work0()), scan_inputs)
            return (M_f, xy_seq, work_w) if want_echo else (M_f, work_w)

        if want_echo:
            M_final, xy_seq, work_w = jax.jit(jax.vmap(simulate_walker, in_axes=(0, 0, 0)),
                                              compiler_options=walk_compiler_options())(r0, walker_keys, uw)
            # xy_seq: (n_walkers, n_t, n_meas) complex -> walker-mean at the echo steps
            signals = _read_bloch_echoes(xy_seq, echo_steps, carrier, unwind)
        else:
            M_final, work_w = jax.jit(jax.vmap(simulate_walker, in_axes=(0, 0, 0)),
                                      compiler_options=walk_compiler_options())(r0, walker_keys, uw)  # (n_w,n_meas,3)
            signals = np.asarray(jnp.mean(M_final[:, :, 0] + 1j * M_final[:, :, 1], axis=0))
        # the forward engine has no walk object to carry the record: it goes to the run and the log
        hits, cross, exh = (None if w is None else int(np.asarray(w, np.int64).sum()) for w in work_w)
        work = dict(walker_steps=int(n_walkers) * int(n_t) * int(step_fn.n_sub), n_hits=hits, n_crossings=cross,
                    exhausted_steps=exh, bounce_budget=(None if geometry.bounce_loop is None else int(geometry.bounce_loop.budget)))
        run.phase("walked", work=work)
        if exh:
            warnings.warn(f"{exh} walker-steps exhausted the bounce budget of {work['bounce_budget']} with path left "
                          f"untested; the budget is too small for this substrate at this step.", RuntimeWarning, stacklevel=2)
        if hits is not None:
            _log.info("bloch walk work: %s", work)

        if return_mz:
            mz = np.asarray(jnp.mean(M_final[:, :, 2], axis=0))
            return signals, mz
        return signals


# ── magnetization transfer: fused forward walk + binding + Bloch ────────────────
def _equilibrate_burnin(step_fn, r0, walker_keys, uw, M_init, n_meas, dt, dwell_time, criterion):
    """RF-off / gradient-off burn-in of the fused MT walk through
    :func:`dmipy_sim.engine.mt.equilibrate_burnin_plateau` under ``criterion``
    (:func:`dmipy_sim.engine.mt.burnin_criterion`): one chunk is ~one dwell of this engine's
    step function with every sequence input zeroed. Returns equilibrated positions, per-walker
    residual bound counter (sub-steps), advanced keys, and the burn-in's record (criterion, chunks, occupancy,
    ``converged``)."""
    from .mt import equilibrate_burnin_plateau
    n_walkers = r0.shape[0]
    n_chunk = int(max(4, round(float(dwell_time) / dt)))       # ~one dwell (turnover unit)
    z1 = jnp.zeros((n_chunk,), jnp.float32)
    burn_inputs = (jnp.zeros((n_chunk, n_meas, 3), jnp.float32), z1, z1, z1, z1, z1)

    def chunk_walker(r_w, key_w, uw_w, brem_w):
        (r_f, _, key_f, _, brem_f), (_, bf_seq) = jax.lax.scan(
            step_fn, (r_w, M_init, key_w, uw_w, brem_w), burn_inputs)
        return r_f, key_f, brem_f, jnp.mean(bf_seq)         # the walker's chunk-mean bound fraction

    chunk = jax.jit(jax.vmap(chunk_walker, in_axes=(0, 0, 0, 0)), compiler_options=walk_compiler_options())

    def chunk_fn(r, keys, brem):
        return chunk(r, keys, uw, brem)

    r, keys, brem, record = equilibrate_burnin_plateau(
        chunk_fn, r0, walker_keys, jnp.zeros((n_walkers,), dtype=jnp.float32), criterion)
    return r, brem, keys, record


def _make_bloch_mt_step_fn(geometry, D, dt, n_sub, T2, T1, M0, off_res_global,
                           kappa_MT, dwell_time, T2_bound, T1_bound, off_res_bound,
                           rho=0.0, field_fn=None):
    """Per-timestep fused body: an ``n_sub`` binding sub-walk over ``dt``, evolving the
    walker's magnetization STATE-RESOLVED at the sub-step level.  Each sub-step the
    walker is free or bound; the RF nutates it either way (both pools feel B1, as in
    the two-pool Bloch--McConnell system), off-resonance precession and relaxation are
    applied with the walker's CURRENT-state rates (bound -> short-``T2_bound`` -> the
    tipped transverse dephases -> emergent saturation), and the single magnetization
    carries across bind/release = exact longitudinal + transverse exchange (no blend).
    Fine sub-stepping resolves the nutation/precession/relaxation Trotter split, so the
    ensemble converges to the exact two-pool ODE at the Monte-Carlo noise floor.  The
    gradient (diffusion-encoding) phase and crusher stay at the dt level (unchanged for
    the pure-diffusion path).  Carry ``(r, M, key, u_crush, bound_rem)``; scan output
    ``(Mxy, bf)``.  The final ``bound_rem`` flags which walkers are bound at readout, so
    the driver can report the observable FREE-pool signal (the bound pool is MR-dark).
    """
    dt_sub = dt / n_sub
    # Everything here is float32.  This used to be float64, which required flipping JAX's
    # `jax_enable_x64` PROCESS-WIDE (there is no other way to get float64 in JAX -- an explicitly
    # requested float64 array silently truncates to float32 without the flag) and never restoring
    # it, so every computation traced afterwards changed precision.  That broke `Mesh`, whose
    # bounce-loop carries were int32 while `argmin` returns int64 under x64, and made test outcomes
    # depend on run order.
    #
    # The stated reason was that the off-resonance phase reaches 10^2-10^3 rad over ~10^5-10^6
    # sub-steps and float32 loses it.  It does not: the phase is never accumulated into a growing
    # scalar, it is applied as a per-sub-step Rodrigues increment, so there is no large-plus-small
    # addition to lose.  Measured on the Z-spectrum saturation this rationale points at (CW off
    # resonance, t_sat 25 ms, offsets to 8 kHz = 1257 rad, 3 seeds, walk bit-identical between the
    # two because every RNG draw is explicitly float32):
    #
    #   offset      0 Hz    500    1000    3000    8000
    #   |f32-f64|  0.0020  0.0013  0.0014  0.0020  0.0014
    #   seed spread 0.0079  0.0048  0.0022  0.0020  0.0016
    #
    # The precision difference is under the Monte-Carlo noise at every offset and 4x under it at the
    # worst.  The Rodrigues coefficients below are already in cancellation-free half-angle form,
    # which is what actually keeps the small per-sub-step angles accurate.  See #70.
    _F = jnp.float32
    inv_nsub = _F(1.0 / n_sub)
    step_len = jnp.float32(np.sqrt(6.0 * D * dt_sub))
    kappa_over_D = jnp.float32(kappa_MT / D)
    dwell_steps_mean = jnp.float32(dwell_time / dt_sub)
    invT2_free = _F(1.0 / T2) if T2 is not None else _F(0.0)
    invT1_free = _F(1.0 / T1) if T1 is not None else _F(0.0)
    invT2_bound = _F(1.0 / T2_bound)
    invT1_bound = _F(1.0 / T1_bound)
    M0f = _F(M0)
    dt_sub_f = _F(dt_sub)
    gamma_dt = _F(GAMMA * dt)
    gamma_dt_sub = _F(GAMMA * dt_sub)                          # susceptibility precession / sub-step
    global_carrier = _F(2.0 * np.pi * float(off_res_global) * dt)
    bound_carrier = _F(2.0 * np.pi * float(off_res_bound) * dt)
    rho_over_D = _F(rho / D)
    reflect_lw = geometry.reflect_with_log_weight
    has_perm = geometry.permeability is not None and float(geometry.permeability) > 0.0
    if has_perm:
        # a permeable wall, as the vector-Bloch walk without binding takes it: a permeability constant in time, one
        # number or one per object, the crossing decided before the binding is
        from .physics import membrane_kappa
        interact = geometry.interact
        kappa_perm = membrane_kappa(geometry, float(D), dt_sub)[0](None)

    def step_fn(carry, inputs):
        r, M, key, uc, bound_rem = carry
        g_t, rf_dflip, rf_axis, rf_carrier, crush_rate, rf_unwind = inputs
        flip_sub = rf_dflip * inv_nsub                          # RF flip per sub-step
        # off-resonance precession per sub-step (free pools + optional bound offset)
        carr_free_sub = (global_carrier + rf_carrier) * inv_nsub
        carr_bound_sub = bound_carrier * inv_nsub

        def inner(c, _):
            r, M, key, bound_rem = c
            if has_perm:
                key, step_key, stick_key, dwell_key, perm_key = jax.random.split(key, 5)
            else:
                key, step_key, stick_key, dwell_key = jax.random.split(key, 4)
            is_bound = bound_rem > jnp.float32(0.0)
            unit = pair_step(step_key)
            # rho_over_D = 1 -> dlog = -2 Sum d_perp; the binding local time is -dlog
            if has_perm:
                hit = interact(r, unit * step_len, kappa_over_D=kappa_perm, rho_over_D=jnp.float32(1.0), key=perm_key)
                r_free, dlog = hit.r, hit.dlog_w
            else:
                r_free, dlog = reflect_lw(r, unit * step_len, jnp.float32(1.0))
            local_time = -dlog
            p_stick = bind_probability(kappa_over_D, local_time)
            newly = (~is_bound) & (jax.random.uniform(stick_key, dtype=jnp.float32) < p_stick)
            u_dwell, u_when = jax.random.uniform(dwell_key, (2,), dtype=jnp.float32)
            dwell_draw = (-jnp.log(jnp.maximum(u_dwell, jnp.float32(1e-20))) * dwell_steps_mean
                          * dwell_scale(kappa_over_D, local_time))         # with the encounter's geminate rebinds
            # the encounter falls uniformly in the sub-step: the dwell left at its end is the draw less the time from
            # the encounter to the end (a dwell shorter than that is over within the sub-step)
            dwell_left_ = dwell_left(dwell_draw, jnp.float32(1.0), u_when)
            r_next = jnp.where(is_bound, r, r_free)             # frozen while bound
            bound_rem_next = jnp.where(is_bound, bound_rem - jnp.float32(1.0),
                                       jnp.where(newly, dwell_left_, jnp.float32(0.0)))
            # the share of this sub-step the spin spends bound: the dwell left (up to the sub-step) of a bound spin,
            # from the encounter on for one that binds
            phi = jnp.where(is_bound, jnp.minimum(bound_rem, jnp.float32(1.0)),
                            jnp.where(newly, jnp.minimum(dwell_draw, u_when), jnp.float32(0.0)))
            # --- spin evolution for THIS sub-step, resolved by state ---
            # Strang split (symmetric, O(dt_sub^2)): half relaxation, one EXACT rotation
            # about the effective field, half relaxation.  The rotation solves
            # dM/dt = omega_eff x M exactly with omega_eff = (w1 cos ax, w1 sin ax, dw)
            # (rotation vector k = omega_eff*dt_sub), fusing RF nutation and off-resonance
            # precession; symmetrising the relaxation removes the rotation/relaxation split
            # error that matters for the fast bound pool (dt_sub*R2_bound ~ O(0.05)).
            invT2 = phi * invT2_bound + (_F(1.0) - phi) * invT2_free
            invT1 = phi * invT1_bound + (_F(1.0) - phi) * invT1_free
            E2h = jnp.exp(-0.5 * dt_sub_f * invT2)
            E1h = jnp.exp(-0.5 * dt_sub_f * invT1)
            mx = M[:, 0] * E2h                                   # first half-relaxation
            my = M[:, 1] * E2h
            mz = M0f + (M[:, 2] - M0f) * E1h
            dphi = carr_free_sub + phi * carr_bound_sub
            if field_fn is not None:                            # susceptibility off-resonance
                dphi = dphi + gamma_dt_sub * field_fn(r_next).astype(_F)  # at the spin's position
            kx = flip_sub * jnp.cos(rf_axis).astype(_F)
            ky = flip_sub * jnp.sin(rf_axis).astype(_F)
            kz = dphi
            th2 = kx * kx + ky * ky + kz * kz
            th = jnp.sqrt(th2)
            ca = jnp.cos(th)
            # Rodrigues coefficients in numerically STABLE form: the naive (1 - cos th)/th^2
            # suffers catastrophic cancellation for the small per-sub-step angles here, so use
            # the exact half-angle identity (1 - cos th)/th^2 = 1/2 (sin(th/2)/(th/2))^2 and
            # sinc for sin(th)/th -- both cancellation-free (evaluated in float64, _F).
            sb = jnp.where(th > _F(1e-12), jnp.sin(th) / th, _F(1.0))
            half = _F(0.5) * th
            sh = jnp.where(half > _F(1e-12), jnp.sin(half) / half, _F(1.0))
            cb = _F(0.5) * sh * sh
            kdotM = kx * mx + ky * my + kz * mz                  # (n_meas,)
            crx = ky * mz - kz * my                              # (k x M)
            cry = kz * mx - kx * mz
            crz = kx * my - ky * mx
            Rx = ca * mx + sb * crx + cb * kx * kdotM            # Rodrigues rotation
            Ry = ca * my + sb * cry + cb * ky * kdotM
            Rz = ca * mz + sb * crz + cb * kz * kdotM
            # second half-relaxation + surface relaxivity (discrete free-contact weight)
            surf = jnp.where(is_bound | newly, _F(1.0),
                             jnp.exp(rho_over_D * dlog))
            Mx = Rx * E2h * surf
            My = Ry * E2h * surf
            Mz = M0f + (Rz - M0f) * E1h
            return (r_next, jnp.stack([Mx, My, Mz], axis=1), key, bound_rem_next), \
                   phi

        (r_new, M_sub, key, bound_rem_new), bacc = jax.lax.scan(
            inner, (r, M, key, bound_rem), None, length=n_sub)
        bf = jnp.mean(bacc)                                     # bound occupancy this dt
        # Return from the RF frame after the last sub-step. The gradient and
        # crusher are also z rotations and commute with the frame change.
        dphi_g = gamma_dt * (g_t @ r_new) + crush_rate * uc
        dphi_g = jnp.where(rf_unwind != 0.0, dphi_g + rf_unwind, dphi_g)
        cg, sg = jnp.cos(dphi_g), jnp.sin(dphi_g)
        Mx = cg * M_sub[:, 0] - sg * M_sub[:, 1]
        My = sg * M_sub[:, 0] + cg * M_sub[:, 1]
        M_out = jnp.stack([Mx, My, M_sub[:, 2]], axis=1)
        return (r_new, M_out, key, uc, bound_rem_new), (Mx + 1j * My, bf)

    return step_fn


def _simulate_bloch_mt(n_walkers, diffusivity, waveform, geometry, *,
                       T2, T1, M0, off_resonance_hz, seed, r0, return_mz,
                       surface_relaxivity, kappa_MT, dwell_time, T2_bound,
                       T1_bound, off_resonance_bound, sub_steps, return_bound_frac,
                       equilibrate_binding="burnin", susceptibility=None):
    """MT forward path (see ``_simulate_bloch``).  Returns ``signals`` then, in order,
    ``mz`` (if ``return_mz``) and the walker-mean ``bound_frac`` time series (n_t - 1,)
    (if ``return_bound_frac``).  Entry ``j`` of ``bound_frac`` is the state after played step ``j``, at sample
    ``j + 1`` of the grid."""
    if dwell_time <= 0.0:
        raise ValueError("dwell_time must be > 0 when kappa_MT > 0 (MT on).")
    from .mt import refuse_unsupported_permeable_mt
    refuse_unsupported_permeable_mt(geometry, "_simulate_bloch", schedule=False)
    if not geometry.has_walls:
        raise TypeError(f"{type(geometry).__name__} has no walls; MT "
                        "binding needs the boundary-local-time channel "
                        "(Sphere / Cylinder / Box1D / Ellipsoid / Mesh).")
    D = float(diffusivity)
    seq, G, dt, echo_steps = _sequence_inputs(waveform, geometry)
    n_meas, n_t, _ = G.shape

    sub_steps = resolve_sub_steps(geometry, D, dt, surface=float(surface_relaxivity) > 0.0,
                                  mt_dwell_time=dwell_time, mt_kappa=float(kappa_MT), override=sub_steps,
                                  f_band=band_hz(G, dt))

    dflip, axis, carrier, unwind = _build_rf_schedule(seq.rf, dt, n_t)
    crush_rate, has_crush = _build_crusher(seq.crusher, dt, n_t)
    G_scan = jnp.asarray(np.transpose(G, (1, 0, 2)), dtype=jnp.float32)
    scan_inputs = (G_scan,
                   jnp.asarray(dflip, dtype=jnp.float32),
                   jnp.asarray(axis, dtype=jnp.float32),
                   jnp.asarray(carrier, dtype=jnp.float32),
                   jnp.asarray(crush_rate, dtype=jnp.float32),
                   jnp.asarray(unwind, dtype=jnp.float32))

    master_key, r0, walker_keys, _ = seed_walkers(geometry, n_walkers, seed, r0)
    uw = (jax.random.uniform(jax.random.fold_in(master_key, 0xC0FFEE), (n_walkers,),
                             dtype=jnp.float32) if has_crush
          else jnp.zeros((n_walkers,), dtype=jnp.float32))

    field_fn = None
    if susceptibility is not None:
        field_fn = (susceptibility.delta_bz_fn()
                    if hasattr(susceptibility, "delta_bz_fn") else susceptibility)
    step_fn = _make_bloch_mt_step_fn(geometry, D, dt, int(sub_steps), T2, T1,
                                     float(M0), float(off_resonance_hz), float(kappa_MT),
                                     float(dwell_time), float(T2_bound), float(T1_bound),
                                     float(off_resonance_bound), rho=float(surface_relaxivity),
                                     field_fn=field_fn)
    M_init = jnp.zeros((n_meas, 3), dtype=jnp.float32).at[:, 2].set(jnp.float32(M0))
    dwell_steps_mean = float(dwell_time) / (dt / int(sub_steps))   # residual dwell in sub-steps

    # ── bound-pool initial condition (the thermal-equilibrium occupancy k_f/(k_f+k_r)) ──
    from .mt import resolve_equilibrate_mode, surface_to_volume
    mode = resolve_equilibrate_mode(equilibrate_binding, geometry, G=G, T2=T2, T2_bound=T2_bound)
    S_V = surface_to_volume(geometry)
    P_eq = (kappa_MT * S_V) / (kappa_MT * S_V + 1.0 / dwell_time) if S_V is not None else None
    converged = True
    if mode == 'fast':
        ek = jax.random.fold_in(master_key, 0xB0117E)
        u_state, u_dwell = jax.random.uniform(ek, (2, n_walkers), dtype=jnp.float32)
        bound_rem0 = jnp.where(u_state < jnp.float32(P_eq),
                               -jnp.log(jnp.maximum(u_dwell, jnp.float32(1e-20)))
                               * jnp.float32(dwell_steps_mean), jnp.float32(0.0))
        run_keys = walker_keys
    elif mode == 'burnin':
        from .mt import burnin_criterion
        criterion = burnin_criterion(geometry, kappa_MT, dwell_time, D,
                                     max(4, int(round(float(dwell_time) / dt))) * dt)
        r0, bound_rem0, run_keys, burn_record = _equilibrate_burnin(
            step_fn, r0, walker_keys, uw, M_init, n_meas, dt, dwell_time, criterion)
        converged = burn_record["converged"]
    else:                                                   # 'off': every walker starts free
        bound_rem0 = jnp.zeros((n_walkers,), dtype=jnp.float32)
        run_keys = walker_keys

    def simulate_walker(r0_w, key_w, uw_w, brem0_w):
        (_, M_f, _, _, bound_rem_f), (xy_seq, bf_seq) = jax.lax.scan(
            step_fn, (r0_w, M_init, key_w, uw_w, brem0_w), scan_inputs)
        return M_f, xy_seq, bf_seq, bound_rem_f

    M_final, xy_seq, bf_seq, bound_rem_final = jax.vmap(
        simulate_walker, in_axes=(0, 0, 0, 0))(r0, run_keys, uw, bound_rem0)
    # (n_w,n_meas,3) (n_w,n_t,n_meas) (n_w,n_t) (n_w,)

    # ── equilibration self-check: warn rather than silently return a biased signal ──
    if mode != 'off':
        occ_run = float(jnp.mean(bf_seq))
        if mode == 'burnin' and not converged:
            warnings.warn(f"equilibrate_binding: the burn-in's {burn_record['kind']} criterion did not hold within "
                          f"the cap of {burn_record['max_chunks']} chunks (long-dwell / heterogeneous substrate?); the MT "
                          "signal may be under-equilibrated.", stacklevel=2)
        if P_eq is not None and abs(occ_run - P_eq) > max(0.05 * P_eq, 0.01):
            warnings.warn(f"equilibrate_binding='{mode}': bound occupancy during the sequence "
                          f"({occ_run:.3f}) differs from equilibrium k_f/(k_f+k_r)={P_eq:.3f}; "
                          f"the MT bound pool may be off-equilibrium.", stacklevel=2)

    if echo_steps is not None:
        signals = _read_bloch_echoes(xy_seq, echo_steps, carrier, unwind)
    else:
        signals = np.asarray(jnp.mean(M_final[:, :, 0] + 1j * M_final[:, :, 1], axis=0))

    out = [signals]
    if return_mz:
        # Ensemble-mean Mz over all walkers: each walker is a unit spin toggling between
        # the free and bound environments, so the mean over the whole population is the
        # observable longitudinal magnetization and matches the two-pool oracle's Mz_a to
        # the Monte-Carlo noise floor (the state-resolved sub-step evolution above supplies
        # the exact saturation; no occupancy blend).
        out.append(np.asarray(jnp.mean(M_final[:, :, 2], axis=0)))
    if return_bound_frac:
        out.append(np.asarray(jnp.mean(bf_seq, axis=0)))    # (n_t - 1,)
    return out[0] if len(out) == 1 else tuple(out)
