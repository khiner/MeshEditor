# KHR_audio_rigid_bodies — Design Decisions and Rationale

Non-normative rationale for [KHR_audio_rigid_bodies](extensions/2.0/Khronos/KHR_audio_rigid_bodies/README.md).

## Name and positioning: `KHR_audio_rigid_bodies`

Follow `KHR_physics_rigid_bodies` with Draft status, the KHR prefix, and the `extensions/2.0/Khronos/` directory.

Khronos names extensions `<PREFIX>_<scope>_<feature>`.
The `KHR_audio_graph` and `KHR_audio_emitter` proposals establish the `audio` scope for sources, emitters, listeners, and spatialization.
This extension generates signals for those systems.
A survey of Khronos, OMI, MPEG, and middleware found no conflicting modal or procedural-audio glTF proposal.

The `rigid_bodies` feature name connects sound to `KHR_physics_rigid_bodies` contact events.
It covers acceleration noise, mass properties, surfaces, and contact forces as well as modal synthesis.

The overview includes “modal sound” for search.

## Extension scope

Keep models, acoustic materials, acoustic surfaces, synthesis, acceleration noise, and sustained contact in `KHR_audio_rigid_bodies`.

`physicsMaterials`, `physicsJoints`, and `collisionFilters` are root-level arrays inside `KHR_physics_rigid_bodies`.
`KHR_implicit_shapes` is separate because shape data has prospective consumers outside rigid-body physics.
Separate extensions require independent consumers.
Only contact sound uses acoustic surfaces, while acoustic materials also supply `alpha` and `beta` for resonance.

Specify contact state, composite surfaces, and contact forces together because they share existing JSON data.

Consider `KHR_audio_materials` if sample-based response models or other systems need these resources.

## Optional node roles

`modalModel`, `acousticSurface`, and `gain` are all optional on the node extension object.

Sustained contact is pairwise, and a silent floor or table may contribute only its finish.
`node.KHR_physics_rigid_bodies` uses the same optional-role structure for `motion`, `collider`, `trigger`, and `joint`.

Prefix `modalModels`, `acousticMaterials`, and `acousticSurfaces`, following `physicsMaterials` and `collisionFilters`.
Bare `models` is ambiguous, and bare `materials` conflicts conceptually with core glTF materials.

The expected sequence is vendor prefix, EXT after a second independent implementation, and KHR after a Khronos vote.
The glTF_Physics precedent permits a KHR name before ratification.
Draft review requires a JSON schema, test assets, and a third-party implementation.
Prepare test assets once the specification stabilizes.

## Combined data and behavior

Specify rendering behavior alongside model data while only modal audio renderers use the modes.
Revisit this choice if another extension, such as haptics, uses them.

## Root arrays and node references

Store `modalModels[]`, `acousticMaterials[]`, and `acousticSurfaces[]` under `KHR_audio_rigid_bodies` on the glTF root.
Items inherit `name` from `glTFChildOfRootProperty`.
Nodes reference models and surfaces by index with optional per-instance `gain`.

This follows the registry pattern used by `KHR_lights_punctual` and physics materials.
Nodes share resource data but maintain independent oscillator state.
Node-level `gain` controls each instance, following JASS and Phya global scale factors.

## Vector mode shapes

Store φ as a mass-normalized displacement vector per mode and sample point.
Excitation is the projection aₙ = φₙ(p) · j.

Scalar per-position gains make tangential and normal impulses at one point produce identical excitation.
Vectors preserve direction-dependent timbre and provide the normal-projected surface velocity required by radiation models.
O'Brien 2002, Zheng and James, ModalSound, and WaveBlender retain vectors.

Vectors require three times the scalar storage.
Langlois et al. (2014) report about 100:1 transparent mode-shape compression, a candidate for a later extension.

Retain all three FastFEM eigenvector components in MeshEditor.

## Self-contained sample positions

Sample mode shapes at explicit node-local `positions` independent of any mesh.
The positions transform rigidly with the node.

Tetrahedral meshes generally differ from render meshes because of vertex splits, independent primitive indices, decimation, and LOD changes.

Use collider positions and impulses directly without mapping mesh indices.

The representation supports sparse RealImpact-style strike points, dense WaveBlender-style samples, and physically meaningful interior points.

Per-vertex attributes would require one attribute for each of 30–100 modes and retain the mesh-correspondence constraints.

## Nearest-point and barycentric evaluation

Use the nearest sample for φₙ(p).
With `indices`, implementations SHOULD project p to the nearest triangle point and blend corner vectors barycentrically.

A single kd-tree lookup suffices for nearest-point evaluation without topology.
Its piecewise-constant field can produce discrete timbre changes with sparse samples.
Barycentric interpolation varies timbre continuously, as in van den Doel's “sound map” and WaveBlender's interpolation onto FDTD boundary points.
Langlois et al. (2014) also exploit spatial smoothness for compression.

Nearest-point evaluation converges as density increases, so SHOULD permits simpler renderers to omit triangle projection.

Sample spacing must resolve the spatial wavelength of the highest relevant mode, analogous to the FEM *h* < λ/6 rule.
Otherwise, interpolation across a sign change underestimates excitation.
Lower modes are smoother and usually dominate perception.

## Per-mode decay rates required; Rayleigh material optional

`decayRates` (d, in s⁻¹, envelope e^(−dt)) is a required per-mode array.
The acoustic material (ρ, E, ν, α, β) is optional metadata.

FEM models can derive damping from α and β.
Measured ACME and RealImpact models fit independent per-mode decays.
Material data supports damping re-derivation, uniform-scale rescaling, and Hertz contact-duration estimation.

Rayleigh damping specializes generalized proportional damping to β₁(A) = α₁A, β₂(A) = α₂A (Adhikari 2006, Sterling and Lin 2016).
It cannot fit a different damping-to-frequency exponent.
Sterling and Lin's listeners rated their power-law GPD model less realistic than Rayleigh, leaving its perceptual benefit unresolved.

Differentiable modal renderers fit damping per mode from recordings (Jin et al. 2024).

The Rayleigh form is used at render time only to re-derive damping after uniform rescaling.
The material damping function can generalize without changing this rule.
Omit α and β to preserve fitted decay rates.

Store fitted damping curves as per-mode decay rates because a separate curve has no established audible benefit.

Use decay rate *d* in s⁻¹, the continuous-time form used by van den Doel and Pai, JASS, Phya, and RealImpact.
The appendix converts T60 = ln(1000)/*d* and Q = π*f*/*d*.

## Frequencies: observed (damped) Hz

`frequencies` stores measured damped frequencies in sample-rate-independent Hz.

WaveBlender and openpbso store generalized eigenvalues λ = ω²ρ, which require density to recover Hz.
Measured models and renderers use damped frequency directly.
Recover the undamped value as ω = √((2π*f*)² + *d*²) for rescaling or damping re-derivation.

## Mass normalization convention

Shapes SHOULD be mass-normalized displacement eigenvectors (ΦᵀMΦ = I, M in kg), giving them units of kg^(−1/2).

Mass normalization incorporates density into aₙ = φₙ·j and preserves relative levels across models.
Spatially varying density remains inside *M*.
The openpbso and WaveBlender convention Φᵀ(M/ρ)Φ = I factors out uniform density and requires division by ρ during rendering.
The conventions differ by a √ρ factor on φ.
Measured models may lack a mass matrix, so SHOULD permits fitted data with equivalent amplitudes.

## Mode-major layout + importance ordering

Store `shapes` in mode-major order at m·P + i.
Modes SHOULD follow decreasing perceptual importance.

Mode-major importance ordering permits a renderer to load a prefix of every accessor, following amplitude-sorted Phya and JASS files.
Contact lookup across modes remains strided.
SHOULD permits frequency-ordered FEM output while recommending an inexpensive authoring step.

## Excitation semantics: impulse + position

Express impulse j (N·s) and position p in node-local space at t₀.
Apply the full inverse transform to p and inverse rotation only to j.
Represent sustained contacts as impulse sequences, optionally shaped by the contact-force spectrum.

Impulse and position match the `KHR_physics_rigid_bodies` `rigid_body/applyPointImpulse` interface.
Contact-event transport remains host-defined.
Preserve physical impulse magnitude because mode shapes already account for geometric scale.
Contact-duration shaping remains SHOULD because deriving Hertz τ requires material data, curvature, and effective mass.

Scale aₙ by F̂(fₙ) to attenuate frequencies above about 1/(2τ) according to contact duration.
A sampled pulse applies this spectrum directly, while an output low-pass has an unrelated cutoff.

Finite-patch spatial averaging requires a contact radius absent from the model.
Decay rates already represent higher damping in soft materials.

## Normative relative levels

Sum Σ 2πfₙ aₙ e^(−dₙt) sin(2πfₙt) with any matching impulse response.
Relative amplitudes across modes, excitations, and instances are normative.

This permits biquad banks, complex one-pole updates, frequency-domain synthesis, and wave solvers.
Platforms and mixers control absolute level.
The literature uses the specified sine phase, whose perceptual effect is negligible.

## Far-field pressure source signal

The source signal is the far-field pressure a compact source radiates.
Replace the compact-source factor 2πfₙ with per-mode transfer data when available.
A fixed reference frequency changes only the overall scale.

The modal and acceleration-noise terms must represent the same physical quantity.
Multiplying modal displacement by 2πfₙ produces surface velocity, and the compact-source radiation factor converts that velocity to far-field pressure.
Omitting the factor changes their normative balance by 2πfₙ, especially for small stiff bodies with ultrasonic modes.

The dipole derivative removes the unphysical DC component from acceleration noise.
The modal term requires the same radiation treatment, including its 6 dB per octave tilt.
Roughness-noise measurements also report microphone pressure, enabling direct comparison.

The Helmholtz boundary condition still requires normal velocity as input to a radiation solver.

With compact radiation, measured sliding exponents changed from 0.82 to 0.69 for roughness and from 0.46 to 0.68 for speed.
Both values fall within the ranges from direct numerical simulations (Dang et al. 2013).

## Pressure level at a stated distance

Implementations that provide physical levels state the output quantity and reference distance *r*₀.
They render far-field pressure in pascals at that distance and attenuate each body by *r*₀/max(*d*, *r*₀).

A common physical quantity and distance make levels comparable across assets, objects, and mechanisms.

The clamp inside *r*₀ bounds output for a listener passing through a body.
Directivity, occlusion, and reverberation remain outside this extension.

Determine the active modes at *r*₀ and apply listener attenuation only to the mixed output.
This keeps modal decay independent of listener motion.

## Acceleration noise in scope, mass properties self-contained

Implementations SHOULD render rigid-body acceleration noise from the same excitation as the modes with omnidirectional radiation.
The optional `massProperties` block mirrors `KHR_physics_rigid_bodies` for mass, center of mass, and inertia.
An earlier design let the model override simulation mass to support independent gameplay values.
The current rule uses dynamic physics mass first, then model properties.
If both are absent, implementations MAY derive mass properties from watertight geometry and ρ.

Acceleration noise is the primary sound for small stiff bodies with ultrasonic modes.
Its analytic form (Δv = j/M, Δω = I⁻¹(r×j), half-sine force pulse, dipole far field ∝ ρ₀V·ȧ) requires no precomputed radiation data.
A compact body recoiling at constant volume radiates mainly as a dipole proportional to the acceleration derivative (Curle 1955, Morse & Ingard).
The derivative also removes the raw acceleration pulse's unphysical DC component.
A self-contained model supports audio without a physics extension.
Use the same omnidirectional approximation as for modal radiation and defer directivity.

An earlier draft applied recoil to sustained **F**(*t*) because the compact dipole solution depends only on the net force fluctuation.
Later revisions dropped that proposal for lack of support in sliding-noise models.
Le Bot (2017) projects force onto modes of an elastic plate under a sliding steel cube and models radiation from the plate alone.
A sustained contact couples body mass to the counterface through stiffness, forming a resonator.
A free-body recoil calculation omits this coupling.
The specification leaves the magnitude of sliding recoil open.

## Nyquist culling

Implementations MUST NOT produce aliased output from modes at or above Nyquist.

A resonator just above Nyquist aliases to fs − f and produces a spurious partial.
Implementations may skip the mode or use a higher internal rate with anti-aliased decimation, as in WaveBlender.
The requirement ensures that lower output rates produce a low-passed result without added inharmonic tones.

## Scale semantics

Modal data describes the object at its world size in the scene's *initial* state.
For a uniform size change γ, implementations SHOULD scale ω → ω/γ and φ → γ^(−3/2)φ.
Recompute d from available material α and β because βω² depends on size, then recover f from ω and d.
Zheng and James (2010, Appendix E) derive the uniform scaling laws.

SHOULD permits a minimal renderer to retain stored data.
Non-uniform scale changes mode shapes beyond recovery from stored data.
Leave it undefined following `KHR_gaussian_splatting` for unsupported transforms.
Use the pre-animation state as the scale reference.

## One model instance per GPU render instance

`EXT_mesh_gpu_instancing` creates one independent oscillator bank per render instance with shared node `gain`.
After host attribution, use the composed transform (node global × instance TRS) and place each source at its own origin.
Use identity instance transform as the reference for uniform `SCALE` adjustment.
Non-uniform composed scale remains undefined.

Independent state lets one struck instance sound without affecting its peers.
The host attributes excitations because the physics layer does not define per-GPU-instance colliders.

## Sustained-contact excitation

Render sliding, scraping, and rolling as continuous forces driving the modes, mode shapes, and mass properties used for impacts.

Measure sweep velocity over each body’s surface.
Subtract the two velocity vectors in a common frame to obtain slip.
Pure rolling has equal sweeps and zero slip.
A box sliding on a fixed floor has zero sweep on the box and floor sweep equal to slip.
Partial slip varies continuously between these limits.

A shared sweep speed could silence the sliding box despite motion over the floor.
Traverse and sum each surface independently.
A single synthesized track at the faster sweep is exact for equal sweeps or one stationary surface.
Separate rolling and sliding models would introduce an audible transition across a continuous physical state.
Rigid-body solvers already provide both speeds.

The impulse form is the zero-duration limit of the sustained form.
A renderer using sampled force pulses can substitute the sustained force signal without changing the modal response.

## Contact-force requirements

Specify audible behavior and give an example force model in non-normative Appendix B.
The reference model targets distance-indexed traversal, amplitude scaling near √v·N, contact-area filtering and a force limit far above the load.

Perret-Liaudet and Rigaud (2003) compare Hertzian and linear force laws with the same contact-loss clamp.
Their responses match near the primary peak and differ only at higher frequencies.
The separation nonlinearity controls the main audible behavior, while implementations may choose the force law.

Rough surfaces distribute load across regions that separate and reengage independently.
Clamping only the aggregate force averages out this intermittency.
Per-region clamping remains a SHOULD because it specifies an implementation choice.
Reserve MUST for non-negative force, equal and opposite excitation, and silence at rest.

Appendix B uses a bed of Hertz spots while permitting other models, including direct interface resolution.

Sliding micro-impacts can peak at many times the mean load (Grégoire et al. 2021).
Moving the limiter knee from one to one hundred times the load changed the measured roughness exponent from 0.26 to 0.82.
Published values range from 0.7 to 0.96.
Keep a limit because changing geometry can produce extreme approaches and both force laws grow without bound.

As with [synthesis](#normative-relative-levels), this permits alternatives to Hunt and Crossley while excluding fixed noise independent of motion.

Non-negative force preserves micro-collisions and chatter on separation.
Silence at rest excludes the equilibrium Hertz force from excitation.

Roughness, correlation length, and spectral slope specify an ensemble.
Use `profile` for reproducible heights without prescribing a generator.
A few thousand samples spaced a few microns apart can provide enough surface for an inaudible loop.

*p* is the one-dimensional exponent of the height track stored in `profile`.
For a self-affine surface the two-dimensional power spectrum scales as *q*^−2−2*H* and a line scan scales as *q*^−1−2*H* (Jacobs et al. 2017 Eq. 48).
Inverting the one-dimensional form gives *H* = −(1 + *p*)/2.
The surface fractal dimension is 3 − *H* (Persson et al. 2005 Appendix B), and the profile dimension is 2 − *H* = *p*/2 + 2.5.
The specification gives both *H*, used in contact mechanics, and profile *D*, used in surface metrology.

Van den Doel et al. (2001) give *D* = *p*/2 + 2 for a phonograph-needle model traversing an equivalent height track.
This differs by 0.5 and implies *p* = −1.4 and *H* = 0.2 for a machined surface with measured *D* = 1.3.
Jacobs et al. (2017) report *H* = 0.7–0.9 from atomic to geological scales.
Papangelo et al. (2017) use 0.8 and describe lower values as rare.
At *p* = −2 the self-affine relation gives Brownian *D* = 1.5.
The alternative gives *D* = 1, corresponding to a rectifiable line incompatible with Brownian roughness.
Retain the preset dimensions and recompute *p* = 2*D* − 5.

Only the machined row has a measured dimension.
Recomputing *p* from the illustrative values gives *H* = 0.9 for polished, 0.6 for sandblasted, and 0.5 for cast.
The last two fall below the reported range and need finish-specific measurements.
The table distinguishes finishes primarily through σ and *ℓ*, which span three orders of magnitude.

## Real contact area across regimes

Use *A* = *A*₀ erf(√π *N*/(2 *A*₀ *p*)) with *p* = *E*\*|∇*h*|<sub>rms</sub>/2 (Pastewka and Robbins 2016).
Set *A*₀ to the smaller of the Hertz patch and shared polygon.
The microscale finish is filtered over the width of *A* and longer relief over the width of *A*₀.

At light load the error function linearizes to *A* = *N*/*p*, independent of *A*₀, which is the nominally flat rough result.
At heavy load it saturates at *A*₀, which is the Hertz result.
Molecular simulations of rough spheres from 30 nm to 30 µm validate the parameter-free transition over ten orders of magnitude in load.
The transition depends on roughness divided by smooth-surface penetration, *h*<sub>rms</sub>/δ.
Hertz contact dominates below 0.01 and roughness above 10 (Tiwari and Persson 2020).
Ordinary curved surfaces span this range, making curvature alone insufficient to select a regime.

At face contact the shared polygon can be orders of magnitude wider than micron-scale contacts.
Filtering both scales over the polygon would remove the audible finish.

Greenwood and Tripp model rough spheres using the Greenwood and Williamson model of noninteracting, equal-radius asperities.
Müser et al. 2017 report unreliable interfacial separation and contact-patch-size distributions for this model family.

*p* = *E*\*|∇*h*|<sub>rms</sub>/2 is independent of load and area, producing real area proportional to load at light load.
Numerical studies cited by Pastewka and Robbins agree with Persson's analytical coefficient within their reported accuracy.

Model face contact as individual Hertz spots, each with its own radius.
Persson's *N* exp(δ/*u*₀) describes mean force and omits audible fluctuations from spot separation and reengagement.
Use *u*₀ as the mean-force decay scale to check bed stiffness.

## Asperity radius at the finest surface scale

Set each Hertz spot's radius from the finest resolved curvature, ρ = 2⟨|∇²*h*|²⟩^(−1/2) (Pastewka and Robbins 2016).

Molecular simulations validate this radius in the low-load, first-asperity limit.
Summing spot areas over the height distribution reproduces [the area law](#real-contact-area-across-regimes) within a few percent.
Coarsening the radius to the spot width breaks that agreement because spot area depends on radius while the area law is curvature-independent.

Müser et al. 2017 observe that rms curvature is set by the finest scale while most contact patches are much larger.
They also report that bearing models overestimate typical patch size by a factor of ten, so increasing the spot radius would increase the error.
Real patches merge through long-range elasticity between peaks, beyond the geometry of a single-radius model.

In surface parameters, ρ = λ<sub>s</sub>/(2π|∇*h*|<sub>rms</sub>) √(2(2−*H*)/(1−*H*)).
The factor of two in the Laplacian form converts from profile curvature and is unnecessary for one-dimensional measurements.
The second form requires no moment conversion.
The forms agree across the self-affine range except near *H* = 1, where √(1/(1−*H*)) diverges but sampled second differences remain finite.

Revisit the measurement scale if a distribution of patch sizes replaces equal summit radii.

## Meter-scaled element ribbon and load-bearing strip count

Specify interface dimensions in meters independently of sample count.
Use the full repeat distance along the sweep and four correlation lengths across it.
Divide the load-bearing area by the repeat length for the equivalent width and represent that width as a strip count.

At fixed sample counts, a finer short-wavelength cutoff reduces physical area and increases penetration under the same load.
This changes all bearing statistics.
Pastewka and Robbins (2016) likewise define their domain by wavelength limits and padding between periodic images before discretization.

Sampling the across-sweep direction avoids resolving the finest wavelength over a footprint tens of millimetres wide.
Pastewka et al. 2013 Eq. (B3) gives the captured height-variance fraction as (1 + *H*(1 − (*l*/*L*)²)) / (1 + *H*).
At *L* = 4*l* and *H* = 0.7, the fraction is 0.987.
`SPRING_STRIP_CORRELATIONS` defines this width.

PressedRing/b_Grip uses 272 strips and divides the load by 272.
Tilt increased from 0.403 to 0.512 and flank stiffness from 1.6e6 to 7.9e6 N/m.
The highest-amplitude seated test exponent increased from *n* = 2.49 to 2.59, within the measured 2.5–3 microslip range.
Across fourfold band refinement, summit densities were 2.28, 2.56, and 2.64 × 10¹⁰/m².
Mean summit stiffnesses were 4.13, 4.00, and 3.97 × 10⁷ and mean element crests were 7.52, 7.62, and 7.61 μm.
Strip and bearing widths remain constant.

Four correlation lengths capture the strip spectrum but contain too few bearing asperities.
Pastewka and Robbins 2016 Eq. (5), using asperity radius in place of sphere radius, gives the first-asperity threshold *N*<sub>c</sub> = 0.092 N for this pair.
The full contact carries 4.90 N, while one of 272 strips carries 0.018 N, one fifth of *N*<sub>c</sub>.

Three realizations each at 4, 16, 32, and 64 correlation lengths gave flank moments of 16.9, 6.23, 4.03, and 4.18 × 10¹³.
Strip loads were 0.20, 0.78, 1.56, and 3.1 times *N*<sub>c</sub>.
Corresponding mean bearing widths were 7.12, 9.53, 10.26, and 10.24 × 10⁻⁷ m.
Equation (5) predicts a threshold at 20 correlation lengths and the measurements converge at 32.

Widening a strip increases memory quadratically.
*N*/*N*<sub>c</sub> ≈ 10 would require an 11 mm strip and several gigabytes.
Synthesize eight independent strips sequentially and retain each element's highest summit.
Only the summits persist between realizations.

Eight four-length strips gave a flank moment of 3.67 × 10¹³, close to the single 32- and 64-length results.
Peak memory fell from 1.05 GB to 131 MB.
`SPRING_STRIP_REALIZATIONS` counts strips and `SPRING_STRIP_CORRELATIONS` sizes each strip.

The strip count has a minimum of one and currently ignores whether the combined width fits the footprint.
Limit the number of strips for narrower contacts.

## Measured-profile element synthesis

Build element springs from a field conditioned to reproduce the measured height track in one row.
Recover the radial spectrum by inverting the transverse wavenumber integral.
Use the measured length and spacing for every band in the pair and repeat at the end of the measurement.
Fit correlation length and spectral slope directly to the track.

Without this two-dimensional reconstruction, measured tracks always use the statistical bed.
Comparisons against synthesized tracks would then confound surface source with contact model and prevent removing the bed.

Retain measured heights because a fitted spectrum loses their spatial arrangement.
Derive the band from the measured spectrum for element width and roughness below the measurement cutoff.

A cut of an isotropic field integrates radial-spectrum values at equal or greater wavenumber.
At *q*, the corresponding bin contributes about 2 d*q*<sub>y</sub>/(π*q*).
For a one-correlation-length machined strip this is 1/13 near midband and 1/25 near the top.
Exact inversion amplifies scatter by the reciprocal share, producing 44–96% error over the decaying band.
Regularize this Abel-like inversion on one-sixteenth-octave cells.
Seed it with the one-power-shallower parametric relation and refine multiplicatively against the reconstructed cut.

Field cuts reproduce the trace spectrum within 1% over the decaying band, with a slope ratio of 1.006.
Recovered row heights differ by at most 1e-4 rms height.
On the same surface and grid, the parametric patch is 24–37% low across the band, 14% shallower in slope, and 22–35% high on the plateau.
Discrete perpendicular sampling raises the plateau.
A radial cutoff truncates the integration arc and rolls off a cut before the profile cutoff.
Both methods retain the low-end plateau bias from a strip only four correlation lengths wide.

Revisit parametric inversion if reducing the 24–37% error justifies the added computation.

## Oblique-flank moment over bearing contacts

Tabulate the oblique-flank microslip moment Σ slope²/force over load-bearing summits at each engagement.
Divide bearing stiffness by the same summit count to derive the width for flank tilt.

Each tilted contact dissipates (4/3)*k*<sub>t</sub>²(*a* sin θ)³/(μ*F*) per cycle.
Sum the moments over individual contacts.
An element one quarter of a correlation length wide contains tens of summits, and several can bear at once.
By Cauchy-Schwarz, (Σ slope)² / (Σ force) underestimates Σ slope²/force unless all loaded summits have the same depth.
The error grows with depth variation and depends on the chosen tiling.
Likewise d*F*/d*d* = 2*aE*\* gives width per axisymmetric contact.
Dividing aggregate stiffness by element count would give element width.

The forms agree when one summit bears per element, as in one of four PressedRing surface realizations at its own pressure.
Across all four realizations, the moment increases by up to 1.5×.
The highest-amplitude seated test exponent changed from 2.59 to 2.71 with 76% flank contribution, within the measured 2.5–3 microslip range.

## Flank tilt at bearing-patch width

Use the RMS gradient filtered over the bearing contact width 2*a* for flank tilt.
Here *a* = √(*Rd*) at Hertz depth *d* = 1.5*N*/*K*.

Pastewka et al. (2013, Appendix B) divide the spectrum at *q* = π/*r*<sub>0</sub> for contact radius *r*<sub>0</sub>.
Equation B6 uses lower wavenumbers for curvature and B18 assigns higher ones to roughness within the contact.
Wavelengths shorter than the patch form smaller contacts within it, beyond the resolution of a single element layer.
Müser et al. (2017, §4.2) find that the finest scale sets local RMS gradient while actual patches span much larger areas.

Radius controls the growth of a summit contact under load and is validated in the first-asperity limit.
Tilt is the average material-plane orientation over the existing patch.
Increasing radius inflates area, whereas changing the tilt scale preserves area.

Element width follows d*F*/d*d* = 2*aE*\* and the authored short wavelength sets the minimum tilt scale.
PressedRing/b_Grip bearing contacts are narrower than profile spacing at the contact's current pressure, so they use the finest-scale tilt.
At the previous pressure, 272 times higher, patch-scale tilt was 0.41 versus a finest-scale value of 0.51.

Combining a single Hertz contact with linear area and the summit radius from Pastewka and Robbins (equation 6) cancels load and gradient.
The contact width 2*a* = (3/16)√(2(2−*H*)/(1−*H*)) λ<sub>s</sub> equals 1.10 λ<sub>s</sub> at *H* = 0.7.
A finer band sharpens summits and reduces contact width proportionally, leaving the contact near the shortest resolved wavelength.

ISO 3274 ties the short-wavelength cutoff to stylus tip radius.
ISO 4288 pairs machined Ra 0.1–2 μm with a 0.8 mm filter and 2 μm tip, resolving features down to a few microns.
`mitutoyo_surface_roughness` and `willrich_surface_parameters` in `papers_surface_metrology.tar.gz` reproduce those tables.
Measured profiles therefore omit roughness within their summit contacts.

## Sub-contact roughness compliance

Divide every summit's depth between its Hertz contact and the sub-cutoff surface band inside that contact.
For contact depth *x* and width *w* = 1.5*k*√*x*/*E*\*, mean separation is *u* = γ *A* *w*<sup>*H*</sup>.
The corresponding interface displacement is (3/*H*) *u*.

Pastewka et al. (2013, Appendix B) give a second elastic energy with the same load exponent and a prefactor depending only on γ, β and *H*.
Equation B27 combines both through 1/θ = 1/θ<sub>0</sub> + 1/θ<sub>1</sub>.
At local patch pressure, integrating Persson's d*F*/d(depth) = *F*/*u* over load gives (3/*H*) *u* of depth.
Both depths are powers of load, allowing a shared curve scaled per summit.

Appendix B evaluates *U*<sup>(1)</sup> = *u*<sub>1</sub>*F* at the current load.
Treating that value as the work integral gives a coefficient of (3+*H*)/*H* and overestimates depth by about a fifth.
Persson's K = *p*/*u*<sub>0</sub>, restated by the appendix as Eq. (B28), applies pointwise.

Combine the compliances in series at each summit.
The parallel stiffness is Σ<sub>i</sub>(1/*k*<sub>i</sub> + *u*<sub>i</sub>/*F*<sub>i</sub>)<sup>−1</sup>.
Limit the separation width to the cutoff to avoid counting resolved summits twice.

On PressedRing/b_Grip at 4.90 N over a fourfold short-wavelength span, interface compliance changes 23% with this term and 43% without it.
With the default band, bearing widths decrease from 0.99 to 0.68 μm, active contacts nearly double, and total stiffness changes little.

Appendix Eq. (B6) integrates the spectrum to π/*r*<sub>0</sub>, where *r*<sub>0</sub> is the contact width.
The implementation uses authored-band curvature, making summit sharpness sensitive to the cutoff.
A self-consistent solution must derive width and radius together and use contact width as the cutoff.
For *H* < 1, the upper limit dominates ∫*q*<sup>5</sup>*C*(*q*)d*q*, so convergence requires a physical length.

## Contact stiffness capped by the shared polygon

Integrate collision time using *k* = 2*E*\* *a* and *a* = min(√(*R*\*δ), √(*A*₀<sub>poly</sub>/π)).
The limits are Hertz τ = 2.868 (*m*\*²/(*E*\*² *R*\* *v*))^(1/5) and flat-punch τ = π √(*m*\*/*k*).

Differentiating Hertz *f*<sub>n</sub> = (4/3) *E*\*√*R*\* δ^(3/2) gives d*f*<sub>n</sub>/dδ = 2*E*\*√(*R*\*δ).
At full coverage this equals the stiffness 2*E*\* *a* of a flat punch of radius *a* on an elastic half-space.
The two limits meet continuously without fitting.
For *f* ∝ δ^p, τ ∝ *v*^((1−p)/(p+1)).
Duration scales as *v*^(−1/5) during Hertz growth and becomes independent of speed in the flat-punch limit.

Both laws use the [same area](#real-contact-area-across-regimes) π*a*(δ)², the smaller of the Hertz patch and shared polygon.

Tessellation and slight changes in impact angle can change a manifold from two points to three.
Switching on reported area would then introduce a discontinuity in contact duration.
The continuous cap affects growth only when the patch reaches the polygon boundary.

The rigid punch on a smooth half-space represents the pair's highest stiffness.
Real interfaces first load asperities and therefore produce a softer, longer contact.
Interfacial stiffness should act in series with bulk stiffness.
Edge and corner contacts have singular curvature and remain approximated by the curvature floor.

## Reusable contact description

Derive contact forces from geometry, load, materials, and roughness using distributed springs that bear only where surfaces meet.
Geometric forces and patch-filtered relief cover impacts, scraping, and rolling without switching rules.

[Vibrational coupling](#vibrational-coupling-is-may) also requires instantaneous contact area, including between discrete events.

Thompson et al. (2003) report excessive high-frequency attenuation from analytic spatial averaging compared with springs driven by measured roughness.
Independently loaded springs cover the fully distributed and single-contact limits as load changes.

Hertz assumes smooth surfaces and becomes singular at *R*\* → ∞.
Persson neglects curvature and becomes singular at *A*₀ → 0.
Both roughness relative to smooth penetration and bearing asperity count vary by orders of magnitude across ordinary objects.

Independent springs omit elastic coupling even at light loads, where a coupled solve per step could restore it.
Elastic asperities approximate hard ceramics and soft polymers but fail when machined-steel contact pressure exceeds hardness.
A one-dimensional profile samples bearing asperities along a line.

## Contact curvature comes from the object's own geometry

Derive mean curvature κ at contact from the collider's mesh or its nearest ancestor with a mesh.

Common collision proxies omit render-surface curvature.
A convex hull replaces curvature with facets, while a primitive uses an analytic shape that may not fit the render surface.
Facets can give zero curvature on a curved surface.
Through *R*\* = 1/(κ₁ + κ₂), *k* ∝ √*R*\*, and *a* ∝ *R*\*^(1/3), the error affects stiffness, patch radius, and contact time.
A ceramic bowl represented by a collision hull would receive the contact time of a flat plate.

Analytic curvature is exact when the collision and authored shapes coincide.

Resolve curvature independently of finish.
A foot with its own mesh but an inherited finish needs the foot's curvature even when the body supplies the acoustic surface.

Contact localization requires surface geometry unavailable in a proxy-only renderer.
Mesoscale relief requires the same capability to sample `normalTexture` at **p**.

Johnson describes the gap as *Ax*² + *By*².
The sum *A* + *B* = κ₁ + κ₂ equals half the sum of all four principal curvatures.
Where the contact is axisymmetric the patch is a circle and that sum is the whole solution.
Where the principal curvatures differ the patch is an ellipse whose shape also depends on *B* − *A*, which mean curvature does not carry.
Mean curvature is exact for the common axisymmetric case and needs only one scalar per body.

A curved convex body with a faceted collision hull can report both surface curvature and a facet polygon.
[The patch radius](#contact-stiffness-capped-by-the-shared-polygon) uses the smaller constraint.
Curvature controls patches narrower than a facet and the facet limits further growth.
Using only the polygon would assign a hulled sphere the contact time of a small flat punch.

## One modal model per rigid body and one surface per collider

Resolve the model and surface independently on the contacted collider, then on its nearest qualifying ancestor.
At most one node of a rigid body's hierarchy may carry a model.
Any number may carry a surface.

A machine with rubber feet and a steel shell needs a different surface for each contact site.
Finish, elastic constants, and curvature all belong to the geometry touched.

A compound body's modes span all rigidly connected parts.
Striking a hammer head excites modes extending through the handle.
Models per collider would give one body several uncoupled resonators and make its spectrum depend on which part was struck.

Rigid motion defines a body.
Cups parented to a shelf require separate models.

## One body, one mass: shapes renormalize to the authoritative mass at fixed frequencies

Use one body mass for contact dynamics, Hertz duration, acceleration noise, and mode normalization.
Scale shapes by √(*M*ₛ/*M*) at fixed frequencies for solve mass *M*ₛ and authoritative mass *M*.

A nominal 1 kg box may weigh orders of magnitude more at solid density.
Consistent mass preserves relative levels across mechanisms.

Scaling shapes preserves timbre and the energy imparted by an impulse at mass *M*.
It is exactly the solve of a body whose density and stiffness both scale by *M*/*M*ₛ, a lighter material at the same specific stiffness *E*/ρ.
Specific stiffness varies less across materials than density, supporting this homogeneous approximation.
It also approximates a hollow body with a similar frequency range and larger impulse response.
Actual surface hardness still determines contact time through the material's *E*.

Scaling density alone multiplies frequencies by √(*M*ₛ/*M*).
For the example box a 27-fold shift would put most modes above hearing and suppress the stronger response expected at lower mass.

A renormalized solid is a first-order approximation because total mass gives neither material distribution nor wall thickness.
Use a shell or composite solve for accurate modes.

Normalization to *M* gives modal energy on the scale of *j*²/(2*M*) for impulse *j*, consistent with rigid recoil.

## Absolute surface scales and separate materials

Use a separate surface array with absolute microscale lengths.

Polished and sandblasted steel share material constants while sounding different during scraping.
Combining finish and material would duplicate five constants per finish and introduce precedence conflicts with model materials.
A silent floor can reference the material for contact stiffness independently.

Resizing a polished sphere changes modal frequencies while preserving the finish.
Transform positions by the full inverse and velocities by inverse rotation only to preserve traversal speed over absolute lengths.
UV-mapped relief scales with the node, giving a larger tiled floor larger visible and audible features.

## Two surface scales, with the mesoscale bound to mesh UVs

Use microscale statistics and an optional glTF `normalTextureInfo` for mesoscale relief sampled along the contact path.
Default to the contacted primitive's `normalTexture` to synchronize texture indices across material changes.
This covers 55 of 148 surveyed Khronos sample models.

Inherit the full `normalTextureInfo`, including `scale`, because texture values and scale jointly define the visible gradient.

Resolve the material and UV set on the contacted primitive because another primitive may use different materials or coordinates.

Ren et al. (2010) distinguish collision geometry, visible normal-map relief, and statistical roughness.
Their mesoscale includes tiling, grout, corrugation, knurling, and grain.
The collision mesh is too coarse for them and a statistical finish is orders of magnitude too fine.

A 1 cm steel ball on steel under 1 N has a Hertz radius near 40 µm.
The contact filter strongly attenuates micron-scale finish while transmitting millimeter relief.
Ren's normal impulse remains at zero slip, strengthening rolling more than scraping.

Mesh-independent modes allow separate UV-mapped relief aligned with the visible surface.

Later studies cite Ren's source-filter architecture and fractal friction model but use measured profiles without normal maps.
glTF supplies those maps directly.

Only microscale parameters remain isotropic and uniform per node.

## Waviness as a third surface scale

Store `waviness` and `wavinessLength` alongside the microscale statistics.
Their ratio defines the mesoscale gradient, which reduces the bearing region before resolving the finish.
Waviness must be the longer and gentler scale.

σ and *ℓ* describe load-bearing asperities and their traversal rate.
Waviness limits the region where nominally flat faces approach closely enough to contact.
A cast face may have 1e-4 m roughness over 1e-3 m and 2e-4 m mould-form variation over 2e-2 m, giving the latter a gradient smaller by an order of magnitude.

Treating a large face as uniformly loaded can average out asperity fluctuations and silence the contact.
Waviness can reduce the bearing area and active asperity count by orders of magnitude.
Apply the area law at each scale as two discrete steps of Persson magnification.

Distinct scales prevent double reduction of the bearing area for the same finish.

Explicit zero waviness recovers the nominally flat limit with the full shared polygon available for contact.

Add anisotropic or spatially varying waviness together with the corresponding generalization of microscale parameters.
`normalTexture` already provides spatial variation at the mesoscale.

## Mesoscale field in the element container

Represent the mesoscale as a field band across the full array of surface elements.
Apply one vertical offset per element to support the face on crests above neighboring valleys.
Derive lift from map heights when available or use waviness parameters.
The relief track separately drives contact datum motion because a wide contact produces no such motion from the periodic field.

The statistical model reduces bearing area by mesoscale gradient.
The element model resolves local crests across the footprint directly, making a second area reduction redundant.

A relief map gives spatial variation across the footprint through its height field.
Derive band parameters from those heights.

The relief track follows a fixed path without registration to the contact position.
Synthesize the transverse profile from the trace spectrum as for measured profiles.
Future sampling in the contact frame could make lift position-dependent.

A footprint spanning the full periodic field stays at its maximum support height during traversal.
On a 12 cm face with a 10 cm field, removing track-driven datum motion reduces the mesoscale channel by **50 dB**.
The track therefore supplies datum motion and the field supplies bearing variation.
With the track retained, three relief scenes change by **+0.5, +0.2, and −0.7 dB**, measuring bearing variation alone.

A footprint narrower than the field can receive duplicate reference motion from field and track.
Position-dependent lift at spring evaluation could replace the separate reference signal, with the DC length setting a possible band split.

## Mechanism-based organization

Treat sliding, scraping, and rolling as continuous regimes of roughness excitation.
The specification addresses impacts separately and excludes friction-induced vibration.

Classifying contacts by tangential velocity alone excludes pure rolling (Ren et al.).
A single sweep can silence a sliding box because only the floor has a nonzero sweep.

Rolling-noise prediction for railways and tyres has treated surface roughness as the excitation since Remington 1987.
Akay (2002) distinguishes light-contact asperity impacts from frictional instability under high load, the boundary used here.

Rolling-noise literature uses this term for attenuation of roughness wavelengths shorter than the contact patch.
It reports a cutoff that decreases with speed and stronger filtering for softer contacts, consistent with deriving patch radius from effective modulus.

Akay (2002) also reports separate normal and tangential responses with load-dependent contributions, supporting vector excitation.

## Rolling from surface traversal

Use the same patch filter at all slip speeds, including zero for pure rolling.

Van den Doel et al. (2001) attribute low-frequency rolling sound to collisions just ahead of the contact patch.
They relate collision velocity to contact area but leave the cutoff adjustable.
Derive the cutoff from the Hertz radius using the material constants for stiffness, including for nonspherical bodies.

Agarwal et al. (2021) add a sphere-specific rolling term based on the offset between mass and geometric centers.
Their prescribed motion requires manual mixing of scraping and rolling.
A rigid-body simulation provides slip and sweep velocities directly.

Under Ren's criterion zero tangential velocity selects transient impulses at tessellated contacts.
Rolling sound then depends on mesh density because slip alone cannot distinguish rolling from rest.

Keep restitution and friction in `KHR_physics_rigid_bodies` because acoustic and mechanical values coincide.

Render `roughness` specifies dimensionless optical microfacet statistics.
Use a profilometer to measure acoustic roughness at much coarser scales.
Neither determines the other.

## Traversal is indexed by distance along the path

Index each track by cumulative travel, advancing through new heights even on a retraced path.

Exact retracing would repeat fine structure during rocking, but a one-dimensional track lacks a reference direction for signed motion.
Projection onto instantaneous sweep always gives positive travel and a fixed axis misses perpendicular motion.
Smoothing the axis requires a time constant between reversal and curvature scales.
Two independent axis projections raise diagonal excitation by 3 dB.

Distance has no directional dependence in amplitude or correlation and requires no parameter.
Asperity encounter rate scales with speed irrespective of sign, preserving bandwidth and level.
Exact retracing requires a two-dimensional microscale field.

Agarwal et al. 2021 use a stored two-dimensional field over the contact excursion.
Covering unbounded sliding costs (*T* *f*<sub>Nyquist</sub>)² samples for *T* seconds of non-repeating output, around 6 × 10⁸ for one second at 48 kHz.
The sample count is independent of speed because resolution and extent vary inversely.
A one-dimensional track needs only *T* *f*<sub>Nyquist</sub> samples.
Procedural evaluation stores no field and synthesizes only the octaves resolved by current speed and load.

Sample the two-dimensional mesoscale `normalTexture` at contact position **p**.
In the Khronos sample assets, a single-channel 2048² height map with all mip levels uses 11 MB.
More than half the maps use under 1 MB.
A screened Poisson solve recovers heights independently of the traversal path, extending leaky integration to two dimensions.
Read tangential slopes directly from the map.
Position-based sampling requires UVs at contact, often unavailable on simplified colliders.

## Tangential force split by mechanism

Use two tangential excitation terms.
The geometric term projects contact load onto local surface tilt along each surface's sweep direction.
The frictional term applies Coulomb traction to the force fluctuation along the slip direction.
Neither term has a free parameter.

Coulomb traction is bounded by *μN*.

In Agarwal et al. (2021), **v** in *f*<sub>h</sub> = β₁|**v** · ∇*S*|^β₂ denotes surface traversal.
Substituting slip would remove this term during pure rolling, contrary to their rolling equation.

With Hunt and Crossley damping, *f*<sub>n</sub>∂*h* expands to *k*δ^(3/2)∂*h* + *k*δ^(3/2)*c*<sub>d</sub>δ̇∂*h*.
The velocity term follows the height-change rate used by Agarwal et al. (2021).
Matching terms gives β₁ = *f*<sub>n</sub>*c*<sub>d</sub>∂*h* in N·s·m⁻¹.
A fitted β₁ combines load, dissipation, and surface slope.

Store vector slip and sweep velocities to preserve force directions and use their magnitudes for speed.

A smooth box moving over a rising floor asperity decelerates while the floor receives a forward force.
Only the floor contributes slope because sweep on the box is zero.
A rough ball rolling on a smooth floor reverses the roles and the sign for a given slope.
Apply force along **û**ᵢ for the body's own slope and against it for the other body's slope to preserve equal and opposite excitation.
Applying the same sign to both slopes as in the height sum would violate this symmetry.

Averaging the surfaces gives slope (∂*h*₁ − ∂*h*₂)/2 and halves the magnitude.
A smooth body follows the full rough-surface profile.
Superpose the two single-rough-surface cases to retain full magnitude and antisymmetry.

For independent slopes on a single sounding body, sum and difference have equal RMS.
With both bodies sounding, a shared sign adds excitations that should cancel.

Speeds are frame-independent, but vector subtraction requires a common frame.
Kinematic relations therefore use a common frame before each body's state is transformed locally.
Apply the full inverse transform to position and inverse rotation to directions and velocities.
Preserving velocity magnitude is required because `sampleSpacing` is absolute.

## Vibrational coupling is MAY

Coupling the contact force to the body's own modal displacement is optional.

Coupling produces micro-collisions, chatter, and contact damping absent from open-loop forcing (Zheng and James 2011).
Each force sample depends on prior summed modal state, serializing a per-mode parallel update.
Optional coupling permits open-loop models such as FoleyAutomatic.

The force generator is nonlinear while the bank still superposes excitations linearly.

A full treatment shares one separation between two sounding bodies.
The specification also permits each body to couple only to its own modal state.

## Scope exclusions

- **Radiation transfer** multiplies oscillator output by a per-mode scalar field in PAT through KleinPAT.
  WaveBlender uses the same modal data for a full wave solve.
  Future implementations could store FFAT cube maps as glTF images at about 2 KB per mode using 8-bit textures.
- **Propagation and spatialization** belong to `KHR_audio_graph`, `KHR_audio_emitter` or the host, starting from a monophonic node source.
- **Contact reporting** belongs to the host as in `KHR_physics_rigid_bodies`.
- **Friction-induced vibration** such as squeal, bowing, and brake noise requires bristle state for velocity-weakening limit cycles.
  It can add a force term at the same contact.
- **Anisotropic or varying microscale finishes** exceed the uniform model.
  Use `normalTexture` for directional or spatial variation at the mesoscale.
  Wear would make a surface dynamic, which conflicts with static document data.
- **Thin-shell coupling, fracture, and recorded hybrids** exceed the linear model described in Authoring Notes.
- **Modal analysis** runs at authoring time as described in Appendix A.

The specification provides precomputed results and defines renderer behavior.
Adopted systems in the survey share this structure.
The survey found no adoption for MPEG-4 Structured Audio's programmable synthesis language.

## Optionality and fallback summary

- Use `extensionsUsed` alone.
  Assets SHOULD NOT list this extension in `extensionsRequired`.
- Impact-only rendering is conformant.
- Require `frequencies`, `decayRates`, `positions`, and `shapes` per model.
  All node fields and root arrays are optional.
- Default to nearest-point lookup without `indices` and gain 1.0 without `gain`.
  Model `name` is optional.
  Missing material data limits rescaling, damping recalculation, and duration estimation.
  Use dynamic physics mass first, then `massProperties`, then optional derivation from watertight geometry and density.
- All surface fields are optional.
  The defaults for `roughness`, `correlationLength`, and `spectralSlope` describe a machined finish.
  Synthesize a track when `profile` is missing.
  If `normalTexture` is missing, use the contacted primitive's material `normalTexture`.
  Assume a smooth surface at the mesoscale if neither map is available.
  If `material` is missing, use the material of the node's model.
- Implementations MAY render a subset of modes and couple vibration to contact.
  Implementations MAY render sustained contact.
  They SHOULD use barycentric interpolation, uniform-scale adjustment, duration shaping, and acceleration noise.
  Follow the [contact force requirements](extensions/2.0/Khronos/KHR_audio_rigid_bodies/README.md#contact-force) for sustained contact.
- Requirements prevent aliasing, nonlinear mixing, shared oscillators, attractive contact forces, and noise at rest.
  Preserve absolute finish dimensions and scale mesoscale relief with the node.

## Deferred / future work

- Prepare examples and conformance assets after specification stabilization.
- Add a separate radiation-transfer extension with FFAT cube maps or multipoles.
- Support recorded per-strike impulse responses when audio resources are available.
  Separate `KHR_audio_materials` and nest node roles at that point.
- Model stick-slip squeal as an additional contact force.
- Consider Langlois-style compression for large mode-shape fields.
- Add a `KHR_interactivity` excitation node for impact and sustained-contact state after that ecosystem stabilizes.
- Check MeshEditor conformance for FastFEM vectors, import and export, directional excitation, and sustained contact.
