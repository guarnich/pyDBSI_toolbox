---
title: 'pyDBSI: an open, calibrated implementation of diffusion basis spectrum imaging in Python'
tags:
  - Python
  - diffusion MRI
  - microstructure
  - diffusion basis spectrum imaging
  - multiple sclerosis
authors:
  - name: Francesco Guarnaccia
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: "[Department, University of Verona, Verona, Italy -- TO BE COMPLETED]"
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

Water molecules in the brain move differently depending on what surrounds them: along nerve fibres they
travel easily in one direction, inside or between densely packed cells they are hindered or trapped, and
in fluid-filled spaces they move freely. Diffusion-weighted magnetic resonance imaging (MRI) measures this
motion, and models of the measured signal turn it into maps of tissue structure. Diffusion basis spectrum
imaging (DBSI) is one such model [@wang2011quantification; @wang2015differentiation]. It describes the
signal of each image voxel as the sum of up to two fibre populations, each with its own direction and
diffusivities, plus a spectrum of isotropic components. The weights of the isotropic spectrum are grouped
into a restricted fraction, a hindered fraction and a free-water fraction, which have been used as
markers of cellularity, oedema and tissue loss in multiple sclerosis and other conditions.

`pyDBSI` is an open-source Python package that fits the DBSI model to diffusion MRI data. It takes a
preprocessed diffusion data set, its gradient table, a brain mask and a voxel-wise map of the noise level,
and returns compartment fractions, fibre tensors and directions, voxel-wise standard errors and a
provenance report. It can be used from the command line, which reproduces the Python interface exactly,
or as a library.

# Statement of need

DBSI was introduced more than a decade ago, but its results depend on implementation choices that are
rarely reported in full: how the fibre directions are found, how the isotropic spectrum is discretised and
grouped, how the fit is regularised, and how the noise floor of magnitude images is handled. To our
knowledge no open implementation is available, so studies cannot be reproduced or compared at the level of
the code **[TODO: confirm the availability of the original implementation]**. A second, practical problem is
that the regularisation weights of the fit change the estimated fractions. When they are tuned on each
scan, they follow that scan's noise level and can produce differences between groups of subjects on their
own.

`pyDBSI` addresses both problems. Every step of the estimation is in the source code, tested and documented
next to the function that performs it, and every run writes a report with the software version, the
calibration used and the noise level, so that a set of maps can be traced back to how it was produced. The
regularisation weights are chosen from the data by generalised cross-validation [@golub1979generalized],
either for a single acquisition or once for a whole acquisition protocol from a sample of scans; the
protocol calibration is saved to a file and applied unchanged to every subject of a cohort. The package is
aimed at researchers who use diffusion MRI to study white matter and grey matter pathology, in particular in
cohort studies where many subjects are scanned with one protocol.

# State of the field

Open software for diffusion microstructure is mature. DIPY [@garyfallidis2014dipy] provides tensor,
kurtosis and free-water models [@hoy2014optimization], among many others; AMICO
[@daducci2015accelerated] fits NODDI and related models by convex optimisation; Dmipy [@fick2019dmipy]
composes multi-compartment models; and MRtrix3 [@tournier2019mrtrix3] covers preprocessing, including the
denoising step that also provides the noise map used here [@veraart2016denoising]. Spectrum approaches
related to DBSI, such as restriction spectrum imaging [@white2013probing], share the idea of an isotropic
spectrum but differ in the model and the estimator. None of these packages implements DBSI.

We wrote a dedicated package rather than a module of an existing library because DBSI is not a single
model fitted by one optimiser: it is a staged estimator, with direction detection, model selection
between one and two fibres, a joint re-estimation of tensors and fractions, and a protocol-level
calibration with its own file format. These pieces need their own data structures and their own tests.
The package reads and writes standard NIfTI files and works on the outputs of common preprocessing
pipelines, so it can sit next to the tools above rather than replace them.

# Software design

The fit proceeds in stages, each of which addresses a known weakness of a single regularised fit:

1. **Detection.** A non-negative least-squares problem [@lawson1995solving], regularised separately on its
   anisotropic and isotropic parts, is solved over a dictionary of fibre directions and diffusivities and an
   isotropic grid, and up to two fibre directions are extracted from the anisotropic weights.
2. **Fibre estimation.** For a single fibre, the direction is refined in a cone around the detected one and
   the tensor is re-estimated jointly with the fractions by variable projection [@golub2003separable]. For
   two fibres, the fibre fraction is re-estimated on the detected support and both tensors are fitted
   jointly; a two-versus-one test decides whether the second population is supported by the data.
3. **Fractions.** The final fractions are estimated with the fitted fibres and three fixed isotropic
   components, one per class, so that each reported fraction has a single, fixed meaning; fibres whose
   final fraction is below a threshold are removed.

Magnitude images have a positive noise floor that biases the signal at strong diffusion weighting. The
package removes it by inverting the mean of the Rician distribution [@gudbjartsson1995rician], or of the
non-central chi distribution when the coil channels were combined by sum of squares
[@constantinides1997signal], using the voxel-wise noise map. For each output, a standard error is computed
from the Fisher information of the final fit.

The numerical core is compiled with Numba [@lam2015numba], so that a whole-brain fit runs in parallel on a
workstation without a compiled extension to install. The 27 output channels are defined in one place and
read by name, and validity masks are written next to the maps, so that values that are absent (for example,
the tensor of a fibre that is not there) are kept distinct from values that are zero. The test suite covers
the numerical kernels, the calibration, the command-line interface and the output contracts; it includes
synthetic voxels with known ground truth and checks that the command-line and library interfaces give
identical maps.

# Research impact statement

`pyDBSI` has been used to process a cohort of people with multiple sclerosis and healthy controls scanned
at one centre, where DBSI was compared with myelin water imaging, NODDI and diffusion kurtosis imaging
**[TODO: cite the preprint or manuscript]**; a study of how the estimates change across five acquisition
protocols in the same subject **[TODO: preprint or manuscript]**; and acquisitions from a second site on a
scanner of a different vendor **[TODO: confirm that this use can be mentioned]**. In all three, the protocol
calibration was used to fit every scan of a protocol with the same regularisation.

# AI usage disclosure

**[TODO: complete with the tools and model versions actually used.]** Generative AI (Anthropic Claude, used
through Claude Code) was used to help write and refactor code, write tests and documentation, and draft
this paper. The author reviewed, edited and validated all AI-assisted outputs, ran the tests and the
validation analyses, and made the design decisions.

# Acknowledgements

**[TODO: funding and whether the sponsor had any role; colleagues who provided data or feedback.]**

# References
