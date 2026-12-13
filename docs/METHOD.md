# How a vertex receives a label

The implementation used for direct labels and the T1 training targets is [pseudo_label_v2.py](../utils/pseudo_label_v2.py). The input is the low-resolution mesh vertex array in metres, its ordered `segIndices` array and the ScanNet axis-alignment transform. A segment ID identifies a connected patch, not an object category. Changing vertex order without remapping the IDs invalidates the experiment.

## Local geometry

1. Apply the 4 x 4 alignment in homogeneous coordinates. The aligned z-axis represents height. The low-level function accepts `None` for already aligned coordinates. The single-scene command rejects a missing or nonfinite alignment matrix for a raw ScanNet scan.
2. Query the point set against itself using a cKDTree. The 16 returned entries normally include the query vertex. For small inputs the effective count is limited to the number of points, with a minimum of four; fewer than four vertices raise an error.
3. Center each neighborhood at its centroid, divide the covariance sum by `k - 1` and use the eigenvector for the smallest eigenvalue as the normal. Its sign does not matter: the tests use `abs(n_z)`. The smallest eigenvalue divided by the sum (denominator bounded below by 1e-12) measures local surface variation.

## Height estimates

Read the `best_parameters` object in [the fixed parameter file](../configs/best_v2_parameters.json). The constructor defaults are development starting values.

| Surface | Orientation gate | Height gate | Fallback |
| --- | --- | --- | --- |
| Floor | abs(n_z) >= 0.75 | z <= Q25 | Q02 |
| Ceiling | abs(n_z) >= 0.65 | z >= Q90 | Q98 |

Q denotes a percentile of **all aligned vertex heights**. The gates include ties and use both conditions. The ranges are not percentages of the distance from the lowest to the highest point. The floor and ceiling estimates are independent.

- Discard nonfinite candidate heights inside `_histogram_mode`. The input XYZ must already be finite for neighbor search. Fewer than 10 finite candidates **or** a candidate range below 1e-8 m triggers the corresponding global fallback. Exactly 10 candidates with sufficient spread are eligible.
- Otherwise start at the minimum candidate height, use bins of width 0.02 m and return the midpoint of the most populated bin. Ties go to the first (lowest) maximum. If fewer than two bin edges are constructed, use the candidate median.
- Project the aligned vertices into XY. For each point take the minimum distance to the finite edges of the convex hull. A degenerate support (fewer than three points or hull construction failure) yields infinite distances. Such a region may still pass the independent vertical-span condition.

## Ordered decisions

Within a segment, take separate medians of z, absolute normal z-component, boundary distance and surface variation. Span is maximum minus minimum z. Apply rules in order, keeping the first match.

| Output | Regional condition |
| --- | --- |
| Floor (0) | median z <= floor estimate + 0.12 m **and** median abs(n_z) >= 0.75 |
| Ceiling (2) | median z >= ceiling estimate - 0.12 m **and** median abs(n_z) >= 0.65 |
| Wall (1) | median abs(n_z) <= 0.35 **and** (median distance <= 0.25 m **or** span >= 1.00 m) |
| Object (3) | Remaining regions in this experiment |

Height tests are one-sided. Broadcast the regional labels to the original vertex order. Confidence is separate from the hard decisions; the main T1 run uses the hard labels. For scoring ScanNet, map NYU40 IDs 2, 1 and 22 to floor, wall and ceiling respectively. The remaining IDs in 3-40 map to object. Unannotated and invalid IDs are ignored in ground-truth scoring. The ScanNet++ mapping is different; see [transfer instructions](EXTENSIONS.md).

## Controls

FRG is a project baseline. It uses floor/ceiling ratios of 0.10 and 0.186 of scene height, respectively. It tests the remaining points in 0.10 m horizontal slices, with a boundary tolerance equal to the larger of 0.025 m and 0.025 times the smaller horizontal extent of that slice. Slices with fewer than five points or a failed hull are skipped. RANSAC-context is a task-specific plane-fitting comparison; use the parameters in `configs/route_a_evidence_v1.json`.

For a matched aggregation comparison use `GeoSPL_no_vertical_span` versus `GeoSPL_pointwise_no_span`. Both omit the region-only span. Comparing the full model directly with the pointwise version would also change the available geometric information. The no-normal ablation removes orientation from both candidate selection and the decision gates.
