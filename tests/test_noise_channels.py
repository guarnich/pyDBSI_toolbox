#!/usr/bin/env python
"""
Pavimento del rumore a L canali (chi non centrale): `noise_channels` (v1.13.0).

PERCHE'. La correzione del primo momento (v1.12.0) assume una magnitudine di Rice (L = 1).
Con la combinazione per somma dei quadrati, frequente con GRAPPA, la magnitudine e' chi non
centrale con L canali effettivi e il pavimento sale: 1.880 sigma a L = 2, 2.350 a L = 3, contro
1.253. Invertita come Rice, quella differenza resta nel segnale. Sullo schema LSP (b fino a
7500, simulazione 2026-12-04) RF +0.05 e HF fino a -0.2 a SNR 50 con L = 3.

COSA SI PROTEGGE.
  1. La media chi non centrale: a L = 1 e' ESATTAMENTE quella di Rice; a L = 2, 3 coincide con
     un Monte Carlo; i pavimenti 1.880 / 2.350; andata e ritorno esatti anche oltre 60 sigma.
  2. L = 1 (default) riproduce la 1.12.0 BIT PER BIT: inversione e fit.
  3. Su un voxel con S = E[M] esatto a L = 3, `noise_channels=3` restituisce le frazioni vere;
     con L = 1 la RF sale (il pavimento non tolto sembra una componente lentissima).
  4. La calibrazione registra L; un protocollo non mescola L diversi; un record scritto prima
     vale L = 1; `from_calibration` impone L e ne rifiuta la ridefinizione.
  5. La CLI: --noise-channels arriva al modello, ed e' rifiutato con --protocol-calibration.
  6. Valori non validi (L < 1, L > 1 con correzioni diverse dal primo momento) rifiutati.

    python tests/test_noise_channels.py
"""
import io, sys, contextlib, warnings, importlib.util
from pathlib import Path
import numpy as np

import dbsi_toolbox
import dbsi_toolbox.model_Niso_adaptive_ff_thr as M
from dbsi_toolbox import DBSI_Adaptive

warnings.filterwarnings('ignore', category=RuntimeWarning)
CLI = Path(__file__).resolve().parents[1] / 'scripts' / 'run_dbsi.py'


def _protocollo(seed=0, shells=(500., 1000., 2000., 3000.), per_shell=8):
    rng = np.random.default_rng(seed)
    bv, bc = [0.0] * 2, [np.zeros(3)] * 2
    for b in shells:
        for _ in range(per_shell):
            v = rng.normal(size=3)
            bc.append(v / np.linalg.norm(v)); bv.append(b)
    return np.array(bv), np.vstack(bc)


def _campione_ncchi(A, sigma, L, n, rng):
    s = A / np.sqrt(L)
    m2 = np.zeros(n)
    for _ in range(L):
        m2 += (s + rng.normal(0, sigma, n)) ** 2 + rng.normal(0, sigma, n) ** 2
    return np.sqrt(m2)


def _voxel_isotropo(bv, frazioni, snr, L, shape=(3, 3, 2)):
    """S = E[M] esatto a L canali, tre compartimenti sui centroidi di Stage D."""
    rf, hf, wf = frazioni
    sig = 1000.0 / snr
    A = 1000 * (rf * np.exp(-bv * 0.15e-3) + hf * np.exp(-bv * 1.0e-3) + wf * np.exp(-bv * 3.0e-3))
    S = sig * M._ncchi_mean(A / sig, L)
    d = np.broadcast_to(S, shape + (len(bv),)).astype(np.float32).copy()
    return d, np.ones(shape, bool), np.full(shape, sig)


def _fit(d, bv, bc, mk, noise, **kw):
    m = DBSI_Adaptive(lambda_aniso=1.0, lambda_iso=0.01, n_iso=6, **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        res, mode = m.fit(d, bv, bc, mk, noise_map=noise)
    n = DBSI_Adaptive.output_map_names(mode)
    g = lambda c: float(np.nanmedian(res[..., n.index(c)]))
    return m, res, {k: g(c) for k, c in (('RF', 'restricted_fraction'), ('HF', 'hindered_fraction'),
                                         ('WF', 'water_fraction'))}


def test_media_e_pavimento():
    a = np.array([0.0, 0.01, 0.5, 1.0, 2.0, 5.0, 20.0, 59.9, 80.0, 500.0])
    assert np.array_equal(M._ncchi_mean(a, 1), M._rician_mean(a)), 'L = 1 deve essere Rice esatto'
    rng = np.random.default_rng(0)
    for L in (2, 3):
        for A in (0.0, 1.0, 3.0, 10.0):
            mc = _campione_ncchi(A, 1.0, L, 400000, rng).mean()
            cf = float(M._ncchi_mean(np.array([A]), L)[0])
            assert abs(cf - mc) / mc < 3e-3, (L, A, cf, mc)
    f = {L: M._ncchi_floor(L) for L in (1, 2, 3)}
    print(f'  pavimenti: L=1 {f[1]:.4f}, L=2 {f[2]:.4f}, L=3 {f[3]:.4f} sigma (Monte Carlo ok)')
    assert abs(f[1] - np.sqrt(np.pi / 2)) < 1e-15
    assert abs(f[2] - 1.87997) < 1e-4 and abs(f[3] - 2.34996) < 1e-4
    for L in (1, 2, 2.5, 3, 4):
        err = np.abs(M._rician_mean_inverse(M._ncchi_mean(a[1:], L), L) - a[1:])
        assert err.max() < 1e-4, (L, err)
        assert np.all(M._rician_mean_inverse(np.array([0.5, M._ncchi_floor(L)]), L) == 0.0)
    print('  andata e ritorno < 1e-4 sigma per L = 1, 2, 2.5, 3, 4, anche oltre 60 sigma')


def _inversa_1_12_0(r):
    """L'inversione della v1.12.0, copiata com'era."""
    grid = M._rician_mean(M._RICIAN_A_GRID)
    r = np.asarray(r, dtype=np.float64)
    a = np.interp(r, grid, M._RICIAN_A_GRID)
    hi = r > grid[-1]
    if np.any(hi):
        a = np.where(hi, np.sqrt(np.maximum(r * r - 1.0, 0.0)), a)
    return a


def test_L1_identico_alla_1_12():
    r = np.concatenate([np.linspace(0, 70, 20001), [100.0, 1e3, 1e4]])
    assert np.array_equal(M._rician_mean_inverse(r), _inversa_1_12_0(r))
    assert np.array_equal(M._rician_mean_inverse(r, 1), _inversa_1_12_0(r))
    bv, bc = _protocollo()
    rng = np.random.default_rng(5)
    S = 0.6 * np.exp(-bv * 0.8e-3) + 0.4 * np.exp(-bv * 2.5e-3)
    d = np.abs(1000 * S + rng.normal(0, 30, (3, 3, 2, len(bv)))).astype(np.float32)
    mk, noise = np.ones(d.shape[:3], bool), np.full(d.shape[:3], 30.0)
    _, r_def, _ = _fit(d, bv, bc, mk, noise)
    m1, r_1, _ = _fit(d, bv, bc, mk, noise, noise_channels=1)
    assert np.array_equal(r_def, r_1, equal_nan=True), 'noise_channels=1 cambia il fit'
    rc = m1.run_report_['rician_clamp']
    assert rc['noise_channels'] == 1.0 and abs(rc['floor_over_sigma'] - np.sqrt(np.pi / 2)) < 1e-15
    assert m1.run_report_['options']['noise_channels'] == 1.0
    print('  inversione e fit identici bit per bit; run report: noise_channels 1.0')


def test_frazioni_esatte_con_L3():
    bv, bc = _protocollo()
    vero = (0.3, 0.2, 0.5)
    for snr in (10, 25):
        d, mk, noise = _voxel_isotropo(bv, vero, snr, L=3)
        _, _, giusto = _fit(d, bv, bc, mk, noise, noise_channels=3)
        _, _, rice = _fit(d, bv, bc, mk, noise)
        e = max(abs(giusto[k] - v) for k, v in zip(('RF', 'HF', 'WF'), vero))
        print(f'  SNR {snr:2d}, dati L=3, vero RF {vero[0]}: noise_channels=3 RF {giusto["RF"]:.3f} '
              f'(err max {e:.4f}) | Rice RF {rice["RF"]:.3f} HF {rice["HF"]:.3f}')
        assert e < 0.005, f'noise_channels=3 non recupera le frazioni vere: {giusto}'
        assert rice['RF'] > vero[0] + 0.01, 'con L=1 il pavimento non tolto dovrebbe alzare la RF'


def test_calibrazione_e_protocollo():
    from dbsi_toolbox import calibrate_protocol
    bv, bc = _protocollo()
    rng = np.random.default_rng(3)
    S = 0.6 * np.exp(-bv * 0.8e-3) + 0.4 * np.exp(-bv * 2.5e-3)
    d = np.abs(1000 * S + rng.normal(0, 30, (4, 4, 2, len(bv)))).astype(np.float32)
    mk, noise = np.ones(d.shape[:3], bool), np.full(d.shape[:3], 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        r3 = DBSI_Adaptive(noise_channels=3).calibrate(d, bv, bc, mk, n_calibration_voxels=30,
                                                       noise_map=noise)
        r1 = DBSI_Adaptive().calibrate(d, bv, bc, mk, n_calibration_voxels=30, noise_map=noise)
    assert r3['model']['noise_channels'] == 3.0 and r1['model']['noise_channels'] == 1.0
    try:
        calibrate_protocol([r3, r1], n_boot=10)
    except ValueError as e:
        print(f'  L diversi nello stesso protocollo rifiutati: {str(e)[:60]}')
    else:
        raise AssertionError('calibrazione di protocollo con L diversi accettata')
    # un record scritto prima della 1.13.0 non ha il campo: vale L = 1 e si aggrega con L = 1
    vecchio = {**r1, 'model': {k: v for k, v in r1['model'].items() if k != 'noise_channels'}}
    assert calibrate_protocol([vecchio, r1], n_boot=10)['model']['noise_channels'] == 1.0
    cal = calibrate_protocol([r3, r3], n_boot=10)
    m = DBSI_Adaptive.from_calibration(cal)
    assert m.noise_channels == 3.0
    try:
        DBSI_Adaptive.from_calibration(cal, noise_channels=1)
    except ValueError:
        pass
    else:
        raise AssertionError('from_calibration ha accettato di ridefinire noise_channels')
    cal_vecchia = {**cal, 'model': {k: v for k, v in cal['model'].items() if k != 'noise_channels'}}
    assert DBSI_Adaptive.from_calibration(cal_vecchia).noise_channels == 1
    print('  record, aggregazione, from_calibration e calibrazioni pre-1.13: ok')


def test_cli():
    spec = importlib.util.spec_from_file_location('run_dbsi', CLI)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = ['--dwi', 'x', '--bval', 'x', '--bvec', 'x', '--mask', 'x', '--noise', 'x', '--out', 'x']
    a = mod.build_parser().parse_args(base + ['--noise-channels', '2.5'])
    assert mod.model_kwargs(a)['noise_channels'] == 2.5
    assert 'noise_channels' not in mod.model_kwargs(mod.build_parser().parse_args(base))
    old = sys.argv
    sys.argv = ['run_dbsi.py'] + base + ['--noise-channels', '3', '--protocol-calibration', 'c.json']
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            mod.main()
    except SystemExit as e:
        assert e.code != 0 and 'noise_channels' in err.getvalue()
        print('  --noise-channels arriva al modello; con --protocol-calibration e\' rifiutato')
    else:
        raise AssertionError('--noise-channels accettato insieme a --protocol-calibration')
    finally:
        sys.argv = old


def test_valori_non_validi():
    for L in (0.5, 0, -1, np.nan, np.inf):
        try:
            DBSI_Adaptive(noise_channels=L)
        except ValueError:
            continue
        raise AssertionError(f'noise_channels={L} accettato')
    bv, bc = _protocollo()
    d, mk, noise = _voxel_isotropo(bv, (0.3, 0.2, 0.5), 20, L=2)
    m = DBSI_Adaptive(lambda_aniso=1.0, lambda_iso=0.01, n_iso=6, noise_channels=2)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m.fit(d, bv, bc, mk, noise_map=noise, _rician_correction='clamp')
    except ValueError:
        print('  L < 1, nan, inf e L > 1 con la clamp rifiutati')
    else:
        raise AssertionError("noise_channels=2 con la correzione 'clamp' accettato")


if __name__ == '__main__':
    falliti = 0
    for fn in (test_media_e_pavimento, test_L1_identico_alla_1_12, test_frazioni_esatte_con_L3,
               test_calibrazione_e_protocollo, test_cli, test_valori_non_validi):
        print(f'\n=== {fn.__name__} ===')
        try:
            fn(); print('  [ok]')
        except AssertionError as e:
            falliti += 1; print(f'  [FALLITO] {e}')
        except Exception as e:
            falliti += 1; print(f'  [FALLITO] {type(e).__name__}: {e}')
    print(f'\n{"tutti i test passati" if not falliti else f"{falliti} test FALLITI"}')
    sys.exit(1 if falliti else 0)
