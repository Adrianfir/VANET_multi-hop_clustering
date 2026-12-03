> **December 3, 2026 path-correction:** Fixes a verified CH-merge/CM_TIMER invariant violation that could raise `false valid CM path` in an ordinary SUMO run. Read [FIX_NOTES.md](FIX_NOTES.md) before resuming experiments.

# VMaSC clustering-only implementation — IEEE TVT 2016

**Reference:** S. Ucar, S. Coleri Ergen, and O. Ozkasap, “Multihop-Cluster-Based IEEE 802.11p and LTE Hybrid Architecture for VANET Safety Message Dissemination,” *IEEE Transactions on Vehicular Technology*, vol. 65, no. 4, pp. 2621–2636, 2016. DOI: 10.1109/TVT.2015.2421277.

## Scope

This is a **real, stateful implementation of the VMaSC multi-hop clustering algorithm in Section III**, not a K-means surrogate, graph partitioner, DHCV variant, or algorithm based on the observed results. It is a **clustering-only, SUMO FCD trace-driven reproduction**, not a full ns-3 implementation of IEEE 802.11p, LTE, packet delivery, or routing.

The VMaSC logic is in `utils/util_helper.py` (`VMaSCProtocol`); its unit-disc, direction-aware physical neighbor graph is in `utils/util.py` (`vmasc_neighbor_graph`). The `data_cluster.py` file calls this protocol from the existing `DataTable` lifecycle. Legacy MMZCA/DHCV helper code remains in the copied framework modules to retain the user's existing interfaces and measurement engine; **that clustering code is not executed** when `config.algorithm == 'VMASC'`.

### Rule-by-rule correspondence

| Paper | Implementation |
|---|---|
| III-A, 5 states IN/SE/CH/ISO-CH/CM | `VMaSCProtocol._transition` |
| III-B, periodic VIB and multi-hop neighborhood | `_compute_scores`, `_multi_hop` |
| Equation (1) average relative speed of same-direction MAX_HOP neighbours | `_compute_scores` |
| III-C, IN_TIMER / CH_TIMER / CM_TIMER and state transitions | `_repair`, `_expire_heads`, `_elect` |
| III-D, Algorithm 1, CH preference then CM, admission and CH election | `_elect`, `_attach` |
| III-E, continuous-neighbor MERGE_TIMER, lower-relative-speed CH retained, size/hop feasibility | `_merge` |
| III-F, preference for existing clusters | `_elect` |

### Published parameters (Table V)

`MAX_HOP=3` (paper evaluates 1, 2, 3), `MAXMEMBER_CH=5` direct CH children, `MAXMEMBER_CM=1` direct CM child, `HELLO_PACKET=200 ms`, `VIB_TIMER=1 s`, `IN_TIMER=2 s`, `SE_TIMER=2 s`, `CH_TIMER=2 s`, `CM_TIMER=2 s`, `JOIN_TIMER=2 s`, `MERGE_TIMER=2 s`. `ISO_CH_TIMER=2 s` uses the same scheduling scale but its precise value is **not independently reported** in Table V: it is an exposed assumption. Original paper uses TR=200 m and 100 vehicles; comparative MMZCA runs sweep TR=100,200,300 m, using user-provided SUMO traces.

## Important modelling boundaries

**This cannot be claimed to reproduce packet-level ns-3 simulation:**

1. The original paper broadcasts `HELLO_PACKET` every **200 ms** and uses `JOIN_REQ`, `JOIN_RESP`, and connection timers. The available FCD contains **one position/speed observation per second** and no actual MAC/PHY packet delivery history. This implementation makes VIB information and eligible join acknowledgements **reliably available** at the next observed SUMO tick and performs feasible join requests immediately. No packet loss, collision, latency, or fading is fabricated. Consequently `JOIN_TIMER` and `VIB_TIMER` are stored as published constants but their packet-loss-dependent behavior cannot be measured; beacon expiration is represented by current physical neighbor discovery and `CM_TIMER`.
2. The paper requires vehicles to move in the **same direction** but does not give a numerical heading threshold. Default `--vmasc-direction-tolerance-deg 90` treats angular difference up to 90 degrees as same-direction; it is configurable and should be disclosed in a manuscript.
3. The paper does not prescribe a complete order for simultaneous distributed decisions or tie-breaking. A deterministic ordering `(average_relative_speed, vehicle_id)` is used. No arbitrary CH-percentage targeting or optimized post-hoc reassignment occurs.
4. `ISO_CH_TIMER` is exposed separately, default 2 s because Table V gives 2 s for the listed state timers but does not explicitly list this one.
5. When a parent is lost, the parent-dependent branch is invalidated. Its members re-enter SE after the VMaSC CM verification; paths marked invalid during the grace interval cannot accept new members.
6. A CH with multiple direct children **cannot simply become a CM in a merge** when `MAXMEMBER_CM=1`. Such a merge is rejected rather than silently rearranging the subtree through an unpublished algorithm.
7. VMaSC's LTE message dissemination is **not** implemented, by request. Only clustering is run. This should be described as a trace-driven clustering implementation rather than the exact ns-3 network implementation.

## File locations

Install these six files in **a separate copy of the original project**, preserving the directory structure:

```text
project/
├── main.py
├── data_cluster.py
├── options/
│   └── constants.py
├── configs/
│   └── config.py
└── utils/
    ├── util.py
    └── util_helper.py
```

Keep your original `hash.py`, `linked_list.py`, `zonex.py`, `graph.py`, and `utils/util_graph.py` and their dependencies. The output ZIP deliberately contains only the six requested files plus documentation and tests.

## Running

Single-window validation:

```bash
python main.py --h-max 3 --datasets mid --transmission-ranges 300 \
  --num-runs 1 --run-length 250 \
  --output-dir simulation_results/VMASC_validation
```

Full 252-window comparison:

```bash
python main.py --h-max 3
```

If the mobility traces are not in `../traffic_data/final_data_Richmondhill_*`, use:

```bash
python main.py --traffic-root /path/to/traffic_data --h-max 3
```

Outputs: `results_<dataset>_TR<tr>_start<start>.csv`, `all_results.csv`, `summary_ci.csv`, `summary_ci_wide.csv`, `experiment_metadata.json`, and `failed_runs.csv` if there are errors. `--resume` only resumes runs whose metadata matches, and `--stop-on-error` raises the first failure. The moving-block-bootstrap 95% intervals reflect **overlapping windows from the same traces**, not independent mobility seeds.

### Role mappings and metrics

Published VMaSC states: `IN`, `SE`, `CH`, `ISO_CH`, `CM`.
For compatibility with the MMZCA stability metrics, **IN and SE are counted in the common 'SA' (unclustered) category**; they are *not* silently promoted to CHs. **ISO_CH counts as a CH** and is additionally tracked in `avg_iso_chs`. Physical root-disconnection intervals retained under `CM_TIMER` count as CM roles but **not** as valid CM coverage or RCAP.

All original VCSM_R, VCSM_CM, CCR_CM, CH/CM episode lifetime, effective/role CH lifetime, and RCAP columns remain, with the added metrics `avg_cm_percentage`, `cm_vehicle_time_coverage`, `valid_cm_vehicle_time_coverage`, `avg_iso_chs`, `avg_in_vehicles`, and `avg_se_vehicles`.

A VMaSC CM may retain its root affiliation during a brief parent-loss interval; its `root_connection_valid` is false during that period, and valid CM service counts exclude it. This distinction avoids inflating network-wide persistent service.

### Tests

With the Python dependencies and existing framework installed:

```bash
python -m pytest -q tests/test_vmasc_core.py tests/test_framework_integration.py
```

The tests include deterministic small topologies, actual DataTable/tick/metrics integration with a synthetic FCD trace, published size/hop constraints, two-hop attachment, isolated nodes, opposite directions, parent-link verification, CH merge, and randomized mobility. **These tests do not prove exact reproduction of ns-3 or results on the full Richmond Hill files**; the original traffic files are not included here.

## Verification audit — December 2026

The first delivered version passed 12 tests but contained **two paper-rule mismatches** detected by a subsequent audit of Sections III-B/III-C:

1. **`CM_TIMER` on actual SUMO departure:** The first version immediately reset a CM when its parent was removed from the central `veh_table`. The paper instead makes the CM wait for `CM_TIMER` without receiving its parent's HELLO packets (Section III-C). The corrected version preserves the temporary CM role but marks the root path invalid for valid-association metrics and prevents the CM from serving as a new attachment parent. Once the missed-parent timeout expires, the affected branch is re-elected.
2. **`SE_BACK` for ISO-CH:** The first version retried election whenever any neighboring CH/CM was visible, even if it was known before the ISO-CH election. The paper specifies a *newly discovered* CH/CM absent from the prior vehicle information base. The corrected version tracks the prior VIB IDs and only triggers `SE_BACK` for newly discovered eligible advertisements.

The originally audited suite contained **17 passing tests**; the path-corrected package contains **19 passing tests**: 12 original, three rule-specific regressions, one randomized arrivals/departures stress test (12 seeds × 60 steps), and one real-DataTable synthetic SUMO departure/timeout test. Test with `python -m pytest -q` from the extracted package directory.

### Fidelity boundary (important for publication)

This remains an **idealized, trace-driven implementation of the VMaSC clustering state machine**, not a byte-for-byte reimplementation of the authors' ns-3 protocol. The source paper's 200 ms HELLO schedule, physical packet losses, VIB refresh/expiration under missing packets, and JOIN request/acknowledgment delivery are not observable in the provided 1 s SUMO FCD input. The current model assumes promptly delivered HELLO/JOIN packets where geometric links exist. The `JOIN_TIMER` and `VIB_TIMER` arguments therefore cannot reproduce their full packet-level effects. The simultaneous event order and 90-degree definition of same-direction travel are deterministic, documented modelling choices. `ISO_CH_TIMER=2 s` is an assumption because the timer's value is not listed in Table V. Neither this audit nor the passing tests verifies the paper's published ns-3 numerical results. A final baseline should be labelled **“VMaSC (trace-driven clustering implementation)”**, with these assumptions disclosed.
