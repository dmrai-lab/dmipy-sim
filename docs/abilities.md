# What the simulator can do, per shape
Each row is a shape a substrate spec can state; each cell was asked of the code, not typed: a smallest spec of that shape with that ability went through a public planning entry.
`yes` = accepted; `no: ...` = the first words of the refusal the code gave; `unknown` = the code neither did it nor refused it by name (a finding); `not asked` = the table has no spec that states it.
The field is asked of the shape with a magnetic layer (myelin) between it and a copy of itself at 0.7 of its size; `yes` = the code has a field route for it.
Backend capabilities the JAX kernels declare: field_in_walk, field_pilot, mt_binding, object_nodes, packed_myelinated, permeability_factor, permeability_table, storage_windows, trial_record, weighted_field. Other abilities state what the spec entry (`walk_cost`, `plan_position_integrals`, `walk`) does.
Make it again: `python tools/ability_table.py` (`--check` compares without writing). Do not edit by hand.

| shape | closed walls | permeable walls | surface relaxation | field of a magnetic sheath | magnetisation transfer | periodic domain | adaptive steps | exact path integrals | compiled backend |
|---|---|---|---|---|---|---|---|---|---|
| sphere | yes | yes | yes | no: pool 'myelin' is magnetic (a susceptibility block) and is inside ['sphere'] walls and outside | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| cylinder | yes | yes | yes | yes | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| ellipsoid | yes | yes | yes | no: pool 'myelin' is magnetic (a susceptibility block) and is inside ['ellipsoid'] walls and outside | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | no: position_integrals: Ellipsoid cannot report reflected path pieces | yes |
| plane | yes | yes | yes | not asked | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | no: position_integrals: PermeableSlab1D cannot report reflected path pieces | yes |
| swept_polyline | yes | no: wall ['cylinders'] is permeable, and the spec is walked pool by pool (closed surfaces | yes | yes, with adaptive steps | yes | yes | yes | no: position_integrals: PackedCurvedCylinders cannot report reflected path pieces | yes |
| sphere_union | yes | no: wall 'union' has permeability but SphereUnion is a single reflecting surface; geometry_from_spec has no | yes | yes | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | no: position_integrals: SphereUnion cannot report reflected path pieces | yes |
| mesh | yes | yes | yes | yes | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | no: position_integrals: Mesh cannot report reflected path pieces | yes |
| label_volume | yes | yes | yes | not asked | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | no: position_integrals: LabelVolume cannot report reflected path pieces | yes |
| packed sphere (inside) | yes | yes | yes | no: pool 'myelin' is magnetic (a susceptibility block) and is inside ['sphere'] walls and outside | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| packed sphere (outside) | yes | yes | yes | no: pool 'myelin' is magnetic (a susceptibility block) and is inside ['sphere'] walls and outside | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| packed cylinder (inside) | yes | yes | yes | yes | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| packed cylinder (outside) | yes | yes | yes | yes | yes | yes | no: adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec walks | yes | yes |
| surface water on cylinder | yes | unknown | unknown | no: walk_surface_pool takes no field_basis | unknown | unknown | no: walk_surface_pool takes no adaptive_steps | no: walk_surface_pool takes no position_integrals | no: walk_surface_pool takes no backend |
