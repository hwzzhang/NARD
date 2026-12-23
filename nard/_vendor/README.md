# Standalone GLASSOFAST

Original authors: Matyas A. Sustik and Ben Calderhead; CRAN packaging by Julien
Clavel. Source: glassoFast 1.0.1, GPL >= 3 (see COPYING).

- https://github.com/cran/glassoFast/blob/master/src/glassofast.f90
- https://cran.r-project.org/package=glassoFast
- Upstream source SHA256: `0e507a3b2904a86e5c97a455b95a3e5389079ad8e83be82b13b11d34b06bca51`

Local modifications (2026-11-05): preserve S in the exact diagonal branch; set its sweep count to
zero; cap reported sweeps at the requested budget; remove the R `intpr` call;
bound each inner coordinate solve to 100000 sweeps and report failure through
`info=1`. `bridge.f90` supplies an explicit ISO_C_BINDING interface, allocated
workspace, and actual iteration/error outputs. No R runtime is needed.

Source installs compile this solver automatically (gfortran or FC).
To rebuild in a writable checkout use `python -m nard.build_fortran`.
The generated `.so` is platform specific. Python checks finite results, positive
definiteness and the objective dual gap. It never silently substitutes sklearn.

The bridge also exposes `nard_glassofast_warm` for adaptive covariance tolerances.
Python starts at a tolerance proportional to the requested full objective gap,
checks that gap, and warm-restarts at a tighter covariance tolerance if needed.
All retries share the declared matrix-sweep budget. This avoids requiring a
1e-12 covariance-change threshold when the actual objective tolerance is 1e-5.
