#!/usr/bin/env python
"""
DBSI Adaptive CLI — the production fit of one session.

Inputs are the fixed starting point of the toolbox: preprocessed DWI (topup,
eddy, N4), bval/bvec, brain mask and the thermal noise map (--noise).
Outputs adapt to the acquisition scheme (2-ISO or 3-ISO).

"""

import argparse
import inspect
import os

from dbsi_toolbox import DBSI_Adaptive
from dbsi_toolbox import load_data
from dbsi_toolbox import save_output_maps


_D = {k: v.default for k, v in inspect.signature(DBSI_Adaptive.__init__).parameters.items()}
_DICTIONARY_OPTS = ('n_ad', 'n_rd', 'anisotropy_ratio')
# v1.10.0: compartment classes, given in um^2/ms on the command line (the unit of the
# literature) and passed to the model in mm^2/s. Fixed by a protocol calibration.
_ISO_CLASS_OPTS = ('iso_thresholds', 'iso_centroids', 'iso_centroid_nrf')
# v1.13.0: the noise model the lambdas were calibrated under. Fixed by a protocol calibration.
_NOISE_OPTS = ('noise_channels',)


def build_parser():
    parser = argparse.ArgumentParser(description="pyDBSI: DBSI Adaptive fit of one session")
    parser.add_argument("--dwi", required=True)
    parser.add_argument("--bval", required=True)
    parser.add_argument("--bvec", required=True)
    parser.add_argument("--mask", required=True,
                        help="Brain mask. REQUIRED: it defines both the fitted voxels "
                             "and the voxels sampled for calibration, so it changes the "
                             "calibrated lambdas, not just the field of view.")
    parser.add_argument("--noise", required=True,
                        help="Thermal noise map (sigma per voxel) in the SAME scale and grid as --dwi: "
                             "the dwidenoise -noise map divided by the N4 bias field (dwibiascorrect "
                             "-bias). Used for the Rician correction and every sigma-normalised "
                             "quantity.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--protocol-calibration", dest="protocol_calibration", default=None,
                        help="JSON of a PROTOCOL calibration (calibrate_protocol + "
                             "save_protocol_calibration). Imposes lambda_aniso, lambda_iso, "
                             "n_iso, the gate and the dictionary options, and refuses data "
                             "whose protocol fingerprint differs. Incompatible with --n-iso, "
                             "--lambda-aniso, --lambda-iso, --n-dirs.")
    parser.add_argument("--n-iso", type=int, default=None)
    parser.add_argument("--lambda-aniso", type=float, dest="lambda_aniso", default=None,
                        help="Stage A regularization strength for the anisotropic detection block.")
    parser.add_argument("--lambda-iso", type=float, dest="lambda_iso", default=None,
                        help="Stage A regularization strength for the isotropic spectrum block.")
    parser.add_argument("--n-dirs", type=int, default=None,
                        help="Number of hemisphere directions for Stage A. Default: protocol-derived.")
    parser.add_argument("--n-ad", type=int, default=None,
                        help=f"Number of AD grid steps for Stage A's detection dictionary. Default: {_D['n_ad']}.")
    parser.add_argument("--n-rd", type=int, default=None,
                        help=f"Number of RD grid steps for Stage A's detection dictionary. Default: {_D['n_rd']}.")
    parser.add_argument("--anisotropy-ratio", type=float, dest="anisotropy_ratio", default=None,
                        help=f"Minimum AD/RD ratio for admissible Stage A pairs. Default: {_D['anisotropy_ratio']}.")
    _um = lambda v: ' '.join(f'{x * 1e3:g}' for x in v)
    parser.add_argument("--iso-thresholds", type=float, nargs=2, metavar=("RF_HF", "HF_WF"),
                        dest="iso_thresholds", default=None,
                        help=f"Compartment boundaries in um^2/ms (= 1e-3 mm^2/s). Default: "
                             f"{_um(_D['iso_thresholds'])} (Wang et al. 2015; Ye et al. 2020). "
                             "Tumour studies use 1.0 1.5 (Han et al. 2023). Other values need "
                             "--iso-centroids.")
    parser.add_argument("--iso-centroids", type=float, nargs=3, metavar=("RF", "HF", "WF"),
                        dest="iso_centroids", default=None,
                        help="Stage D centroids in um^2/ms: the reported RF/HF/WF are their "
                             "weights. Default: 0.15 1.0 3.0; each must lie in its class "
                             "(RF <= RF_HF < HF < HF_WF <= WF).")
    parser.add_argument("--iso-centroid-nrf", type=float, dest="iso_centroid_nrf", default=None,
                        help="Non-restricted centroid of the 2-ISO fallback (single-shell "
                             "protocols), um^2/ms. Default 1.5 with the default thresholds.")
    parser.add_argument("--noise-channels", type=float, dest="noise_channels", default=None,
                        help="Effective number of channels L of the magnitude noise, for the "
                             "noise-floor correction. It depends on HOW the coil channels are "
                             "combined, not on how many there are. Default 1 = Rician: adaptive/"
                             "optimal combine or SENSE, with any number of coil elements and with "
                             "or without acceleration (e.g. GRAPPA 2 + adaptive combine is L = 1). "
                             "Only a sum-of-squares combination gives L > 1, an effective value "
                             "(typically 1-4 even with 32 elements, possibly non-integer) to "
                             "estimate from the data. Check the DICOM first (dcm2niix JSON field "
                             "CoilCombinationMethod). One value per protocol; fixed by "
                             "--protocol-calibration.")
    parser.add_argument("--min-weight-fraction", type=float, dest="min_weight_fraction", default=None,
                        help=f"Stage A direction-selection threshold. Default: {_D['min_weight_fraction']}.")
    parser.add_argument("--fiber-detection-threshold", type=float,
                        dest="fiber_detection_threshold", default=None,
                        help="Reject a voxel's fibers when they reduce the Stage D residual "
                             "by less than this many noise variances (dRSS/sigma^2). Default: "
                             "off. The statistic is always written to "
                             "fiber_detection_stat.nii.gz.")
    parser.add_argument("--two-vs-one-threshold", type=float,
                        dest="two_vs_one_threshold", default=None,
                        help="Crossing vs single fiber by model selection: the crossing is kept "
                             "only where it lowers the Stage D residual by at least this many noise "
                             f"variances. Default: {_D['two_vs_one_threshold']}.")
    parser.add_argument("--no-two-vs-one", action="store_true", dest="no_two_vs_one",
                        help="Switch the two-vs-one test off: the population count is decided by "
                             "min_peak_ratio alone.")
    parser.add_argument("--crossing-dir-refine", action=argparse.BooleanOptionalAction,
                        dest="crossing_dir_refine", default=None,
                        help="Cone search on each crossing population's direction. Default: "
                             f"{'on' if _D['crossing_dir_refine'] else 'off'}; --no-crossing-dir-refine "
                             "keeps the crossing directions on Stage A's grid nodes.")
    parser.add_argument("--crossing-ff-kappa", type=float, dest="crossing_ff_kappa", default=None,
                        help=f"Crossing fiber fraction re-solved before the crossing tensors are "
                             f"fitted, with ridge kappa x (sigma/S0)^2. Default: {_D['crossing_ff_kappa']}.")
    parser.add_argument("--no-uncertainty", dest="no_uncertainty", action="store_true",
                        help="Skip the uncertainty maps (per-voxel Fisher standard error of every "
                             "continuous map, written to toolbox_report/uncertainty_maps/). ON by "
                             "default; they cost a small fraction of the fit.")
    parser.add_argument("--disable-iso-resolve", dest="disable_iso_resolve", action="store_true",
                        help="Disable the Stage D final constrained iso fraction re-solve. It is "
                             "ON by default: for every voxel it re-estimates the compartment "
                             "fractions by NNLS over [detected fibers | fixed iso centroids] on "
                             "the Rician-corrected signal, replacing the over-complete Stage A "
                             "spectrum (which mis-bins RF/HF/WF). Pass this to keep the raw "
                             "Stage A fractions.")
    parser.add_argument("--disable-stagec", dest="disable_stagec", action="store_true",
                        help="Disable the Stage C joint mono-fiber re-solve (Plan A / bias #1 "
                             "fix). It is ON by default: for single-fiber voxels it re-fits the "
                             "fiber tensor (AD,RD) and all compartment fractions jointly on a "
                             "reduced [fiber|iso] dictionary, correcting the fiber_fraction "
                             "inflation / restricted collapse / AD under-estimation of the raw "
                             "two-stage output. Pass this to keep the raw Stage A/B estimates.")
    parser.add_argument("--disable-conc-modulation", dest="disable_conc_modulation",
                        action="store_true",
                        help="Disable the per-voxel angular-concentration modulation of "
                             "lambda_aniso (Plan A). It is ON by default: it re-solves low-"
                             "concentration (diffuse-leakage) voxels with boosted anisotropic "
                             "regularization to suppress isotropic->fiber_fraction leakage, "
                             "while sparing concentrated (genuine-fiber, incl. crossing) voxels. "
                             "Pass this to fall back to a single unmodulated Stage A solve.")
    parser.add_argument("--n-calibration-voxels", type=int, dest="n_calibration_voxels", default=1000,
                        help="Number of brain-mask voxels sampled for data-driven calibration and "
                             "n_iso selection. Default: 1000 (matches DBSI_Adaptive.fit() default;)")
    parser.add_argument("--n-iso-method", choices=["quadrature", "bootstrap", "svd_floor", "fixed"],
                        dest="n_iso_method", default="quadrature",
                        help="How to set n_iso when --n-iso is not given. 'quadrature' (default "
                             ": fixed at 6 by grid convergence -- n_iso is a "
                             "discretisation parameter, not a model order. 'bootstrap': "
                             "bias-variance selection per dataset (pre-1.3.9 default). "
                             "'svd_floor': SVD information limit + empirical floor. "
                             "'fixed': legacy n_iso=31.")
    parser.add_argument("--n-bootstrap", type=int, dest="n_bootstrap", default=50,
                        help="Noise replicates per voxel for the bootstrap n_iso method. Default: 50.")
    parser.add_argument("--force-n-iso", type=int, choices=[2, 3], default=None,
                        help="Override automatic isotropic-model selection (2 or 3)")
    parser.add_argument("--disable-direction-refinement", action="store_true",
                        dest="disable_direction_refinement",
                        help="Disable MRDS-lite two-level cone refinement of Stage A's dominant "
                             "fiber direction (enabled by default). Refinement closes most of the "
                             "AD accuracy gap caused by the fixed Stage A grid's angular "
                             "discretisation, at negligible added cost — see "
                             "core.solvers module docstring 'MRDS-LITE'. Disable only for "
                             "reproducing pre-refinement results or debugging.")
    parser.add_argument("--target-angular-resolution", type=float, dest="target_angular_resolution_deg",
                        default=None,
                        help="Desired final angular precision (degrees) for direction refinement. "
                             f"Default: {_D['target_angular_resolution_deg']}. Ignored if "
                             "--disable-direction-refinement is set.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.protocol_calibration:
        _fissati = [k for k in ('n_iso', 'lambda_aniso', 'lambda_iso', 'n_dirs') + _DICTIONARY_OPTS
                    + _ISO_CLASS_OPTS + _NOISE_OPTS if getattr(args, k) is not None]
        if _fissati:
            parser.error(f"--protocol-calibration already fixes {_fissati}: do not pass them")
    elif args.skip_calibration and (args.lambda_aniso is None or args.lambda_iso is None):
        print("WARNING: --skip-calibration without --lambda-aniso AND --lambda-iso (or "
              "--protocol-calibration): the missing lambda falls back to a fixed built-in "
              "value that was not derived for these data.")
    os.makedirs(args.out, exist_ok=True)

    print("\nDBSI PIPELINE - Adaptive Version (v3, hybrid two-stage)\n")

    data, affine, bvals, bvecs, mask = load_data(
        args.dwi, args.bval, args.bvec, args.mask, verbose=True
    )

    kw = model_kwargs(args)
    if args.protocol_calibration:
        model = DBSI_Adaptive.from_calibration(args.protocol_calibration, **kw)
        print(f"Protocol calibration: {args.protocol_calibration}")
    else:
        model = DBSI_Adaptive(**kw)

    results, model_mode = model.fit(
        data, bvals, bvecs, mask,
        run_calibration=not args.skip_calibration,
        n_calibration_voxels=args.n_calibration_voxels,
        n_iso_method=args.n_iso_method,
        n_bootstrap=args.n_bootstrap,
        noise_map=_load_noise(args.noise, data.shape[:3], affine),
    )

    names = DBSI_Adaptive.output_map_names(model_mode)

    print("\nSaving outputs...")
    saved = save_output_maps(results, names, affine, args.out, model=model)
    skipped = [n for n in names if n not in saved]
    print(f"  {len(saved)} channel maps -> {args.out}/NN_<channel>.nii.gz")
    print(f"  fiber-tensor validity mask -> {args.out}/fiber_valid.nii.gz")
    print(f"  fiber directions, V1-style (X,Y,Z,3) -> {args.out}/dir1.nii.gz, dir2.nii.gz")
    print(f"  toolbox report (run report + dictionary) -> {args.out}/toolbox_report/")
    if getattr(model, 'uncertainty_', None) is not None:
        print(f"  uncertainty maps (standard errors) -> {args.out}/toolbox_report/uncertainty_maps/")
    print(f"  Skipped {len(skipped)} channels (invalid in {model_mode}-ISO mode "
          f"or exact duplicates): {', '.join(skipped)}")

    print("\nDone!")

def _load_noise(path, shape3d, affine):
    """The --noise map as an array on the data grid, or None."""
    if not path:
        return None
    import nibabel as nib
    import numpy as np
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    if arr.shape != tuple(shape3d):
        raise SystemExit(f"--noise {path}: grid {arr.shape} differs from the DWI {tuple(shape3d)}")
    if not np.allclose(img.affine, affine, atol=1e-3):
        raise SystemExit(f"--noise {path}: orientation matrix differs from the DWI (same grid "
                         f"size, different voxel-to-world mapping): not the map of this DWI")
    return arr


def model_kwargs(args):
    """Constructor kwargs from the parsed CLI: only what the user set, plus the
    on/off switches. Anything left out takes the constructor's own default."""
    kw = dict(force_n_iso=args.force_n_iso,
              enable_direction_refinement=not args.disable_direction_refinement,
              lambda_aniso_conc_mod=not args.disable_conc_modulation,
              stagec_refine=not args.disable_stagec,
              iso_resolve=not args.disable_iso_resolve,
              uncertainty=not getattr(args, 'no_uncertainty', False))
    if getattr(args, 'crossing_dir_refine', None) is not None:
        kw['crossing_dir_refine'] = bool(args.crossing_dir_refine)
    if getattr(args, 'no_two_vs_one', False):
        if args.two_vs_one_threshold is not None:
            raise SystemExit('--no-two-vs-one and --two-vs-one-threshold together: choose one')
        kw['two_vs_one_threshold'] = None
    opt = ('min_weight_fraction', 'target_angular_resolution_deg', 'fiber_detection_threshold',
           'crossing_ff_kappa', 'two_vs_one_threshold')
    if not args.protocol_calibration:
        opt = opt + ('n_iso', 'lambda_aniso', 'lambda_iso', 'n_dirs') + _DICTIONARY_OPTS + _NOISE_OPTS
    for k in opt:
        if getattr(args, k, None) is not None:
            kw[k] = getattr(args, k)
    if not args.protocol_calibration:
        for k in _ISO_CLASS_OPTS:
            v = getattr(args, k, None)
            if v is not None:                       # um^2/ms -> mm^2/s
                kw[k] = (v * 1e-3 if k == 'iso_centroid_nrf' else tuple(x * 1e-3 for x in v))
    return kw


if __name__ == "__main__":
    main()
