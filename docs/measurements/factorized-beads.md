# Higher-order finite-bead action

This lane adds an opt-in Takahashi--Imada (TI) action to the HVP-capable
finite-bead API. It does not change the primitive action, the cosine solver,
or the fixed-energy LI-NEB implementation.

## Action and stationarity

Write \(\epsilon=\beta/P\), \(g_i=\nabla V(x_i)\), and let \(M\) be the
diagonal Cartesian mass matrix. The primitive and TI actions are

\[
 S_2 = \sum_i \left[
 \frac{(x_{i+1}-x_i)^T M (x_{i+1}-x_i)}{2\epsilon}
 +\epsilon(V(x_i)-V_{\rm ref})\right],
\]

\[
 S_{\rm TI}=S_2+\frac{\epsilon^3}{24}
 \sum_i g_i^T M^{-1}g_i .
\]

The stationarity equation at bead \(i\) is

\[
 \frac{M(2x_i-x_{i-1}-x_{i+1})}{\epsilon}
 +\epsilon g_i+\frac{\epsilon^3}{12}H_iM^{-1}g_i=0 .
\]

The last term uses `Pes::product`; no dense Hessian is formed. The TI
factorization is fourth order for a trace. It is not a fourth-order
off-diagonal propagator, so this implementation does not advertise that
stronger claim.

## Fluctuation operator and index

For a displacement \(z_i\), set \(u_i=M^{-1}g_i\). The Cartesian action
Hessian product is

\[
 (S_{\rm TI}''z)_i =
 \frac{M(2z_i-z_{i-1}-z_{i+1})}{\epsilon}
 +\epsilon H_i z_i
 +\frac{\epsilon^3}{12}
 \left[D^3V_i(z_i,u_i)+H_iM^{-1}H_i z_i\right].
\]

`Pes::directional` returns \(H v\) and \(D^3V(v,v)\). The mixed term is
obtained by polarization,

\[
 D^3V(z,u)=\frac{D^3V(z+u,z+u)-D^3V(z-u,z-u)}{4}.
\]

The determinant is therefore the primed determinant of

\[
 {\cal F}_{\rm TI}=\epsilon^{-1}M^{-1/2}S_{\rm TI}''M^{-1/2},
\]

with the same declared rigid and time-translation projectors as the
primitive action. The TI correction is nonnegative in the action, but its
Hessian is not positive semidefinite on an anharmonic path because the
\(D^3V(z,u)\) term has no fixed sign. The Morse index must consequently be
re-certified after opting in; it is not inherited from primitive beads.

## Other fourth-order splittings

`SuzukiFractalFourth` returns
`FactorizationRefusal::NegativeTimeStep`. Sheng's and Suzuki's no-positive-
coefficient results forbid a fourth-order product made only from positive
kinetic and potential steps. A negative imaginary-time kinetic step is an
unbounded diffusion kernel, not an honest forward ring-polymer probability.

`ChinForwardFourth` returns
`FactorizationRefusal::StagedCoordinates`. Chin's construction remains a
valid route, but it needs extra potential stages and scheme coefficients.
Mapping it onto the one-coordinate TI ring would silently implement a
different factorization. It should land only with staged-coordinate
stationarity and determinant tests.

Primary sources:

- M. Takahashi and M. Imada, *J. Phys. Soc. Jpn.* **53**, 3765 (1984),
  DOI [10.1143/JPSJ.53.3765](https://doi.org/10.1143/JPSJ.53.3765).
- Q. Sheng, *IMA J. Numer. Anal.* **9**, 199 (1989),
  DOI [10.1093/imanum/9.2.199](https://doi.org/10.1093/imanum/9.2.199).
- M. Suzuki, *Phys. Lett. A* **146**, 319 (1990),
  DOI [10.1016/0375-9601(90)90962-N](https://doi.org/10.1016/0375-9601(90)90962-N).
- S. A. Chin, *Phys. Lett. A* **226**, 344 (1997),
  DOI [10.1016/S0375-9601(97)00003-0](https://doi.org/10.1016/S0375-9601(97)00003-0).
- S. A. Chin and C. R. Chen, *J. Chem. Phys.* **117**, 1409 (2002),
  DOI [10.1063/1.1485724](https://doi.org/10.1063/1.1485724).

The connected X archive was searched for these factorization names and for
posts by journal editors, professors, and national-laboratory scientists.
Both searches returned zero posts. No X post is cited as evidence.

## Measurements

The analytic audit is a six-degree-of-freedom separable oscillator with
\(\beta=20\), \(\omega=0.4\), and exact
\(\ln Q=-6\ln[2\sinh(\beta\omega/2)]\). This is a toy normalization and
convergence check, not an instanton result.

| action | beads at \(|\Delta\ln Q|<10^{-4}\) | error | HVPs for one determinant product |
|---|---:|---:|---:|
| primitive | 1024 | 6.108e-5 | 1024 |
| TI | 64 | 8.125e-6 | 256 |

TI uses one HVP per bead in its stationarity residual and four directional
products per bead in a fluctuation product. On this audit it still reduces
the determinant-product cost fourfold at the target. The P=32 to P=64 TI
error ratio is 15.89, consistent with fourth-order convergence; the
primitive trace is second order. `richardson_in_beads` uses factors 4 and 16
for primitive and TI data respectively.

The `richardson-survey-2` handoff for issue 56 was also checked. Despite the
lane name, it is a survey of Jeremy Richardson's instanton literature, not
an implementation of numerical Richardson extrapolation in bead count. It
documents the primitive RPI saddle and determinant conventions used here
and contains no higher-order bead action to import or duplicate.

The real-system evidence available at the pinned base is a baseline, not a
TI result:

| system | T (K) | method | resolution meeting \(10^{-4}\) in ln value | result and error bar |
|---|---:|---|---:|---:|
| malonaldehyde, GFN2-xTB | 100 | primitive ring | P=16384 | ln kappa 6.5879891597, absolute reference error 2.739e-5 |
| malonaldehyde, GFN2-xTB | 100 | spectral cosine/Hill | accepted side 173 | ln kappa 6.5879617393, absolute reference error 2.619e-8 |
| H + CH4, CBE | 300 | spectral | certified | ln kappa 2.2734060761 +/- 5.103e-8 |
| H + CH4, CBE | 150 | spectral | certified | ln kappa 11.4502262121 +/- 1.244e-7 |
| coupled proton | 150 | spectral cold | certified | ln kappa 1114.397094522 +/- 6.534e-8 |
| coupled proton | 50 | spectral cold | certified | ln kappa 5274.948415518 +/- 6.886e-8 |

The H + CH4 300 K row exponentiates to kappa 9.7126496, consistent with the
deposited i-PI reference 9.7126498 at the shown precision.

The malonaldehyde primitive ladder used 91,753 gradients and 20,822
Hessians in total; its P=16384 rung used 40,965 gradient frames and 8,193
Hessian frames. The accepted spectral calculation used 1,532 gradients and
757 Hessians. These records belong to the
malonaldehyde arm and are not deposited in this repository.

No TI ln-kappa row is claimed for malonaldehyde, H + H2, water dimer, or
ammonia borane. The GFN2 dependency stack is absent from this environment,
the latter systems have no runnable fixtures at this base, and the
`li-pipeline-1` handoff is absent. The real CBE fixture is used to check the
TI action gradient and fluctuation HVP on six beads and 18 Cartesian
coordinates. Extending that derivative check into a rate number requires
the factorized operator to be connected to the pipeline's index-one bead
solver and primed determinant, rather than scoring a nonstationary
primitive path with a modified action.

This is therefore a positive operator-level result and an honest
real-rate measurement gap. The opt-in API lands without changing defaults;
it does not claim a real-system saving that was not measured.
