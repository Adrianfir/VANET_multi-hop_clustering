"""Optional instrumented equivalent of the supplied main loop. Run from the project root."""
import json
import os
import random
import time

import numpy as np

from capacity_audit import CapacityAudit
from configs.config import Configs
from data_cluster import DataTable
from zonex import ZoneID


def run():
    if 'MMZCA_SEED' in os.environ:
        seed = int(os.environ['MMZCA_SEED'])
        random.seed(seed)
        np.random.seed(seed)
    configs = Configs().config
    if not hasattr(configs, 'max_cluster_members'):
        raise RuntimeError('Check the Inputs module used by Configs. The patched parser is missing.')
    area_zones = {}
    for name, mode in [('micro', 'mic'), ('meso', 'mes'), ('macro', 'mac')]:
        area_zones[name] = ZoneID(configs, zoning_mode=mode)
        area_zones[name].zones()
    cluster = DataTable(configs, area_zones)
    audit = CapacityAudit(configs)
    print('CM limits (total, CH direct, relay direct), H_max:',
          configs.max_cluster_members or 'uncapped', configs.max_ch_members,
          configs.max_rn_members, configs.h_max)
    n_chs, n_savs = [], []
    report_every = max(1, int(getattr(configs, 'progress_every', 25)))
    start = time.perf_counter()
    for i in range(configs.iter):
        pre_states = cluster._snapshot_tvct_states()
        cluster.update(configs)
        if (i + 1) % report_every == 0 or i + 1 == configs.iter:
            print(f'MMZCA tick {i + 1}/{configs.iter} (SUMO {cluster.time})')
        cluster.update_cluster(cluster.veh_table.ids(), configs)
        cluster.stand_alones_cluster(configs)
        cluster.update_kernels(configs)
        cluster.record_mmzca_stability()
        cluster.update_tvct(pre_states)
        audit.observe(cluster, configs)
        n_chs.append(len(cluster.all_chs))
        n_savs.append(len(cluster.stand_alone))
    print('capacity_audit:', json.dumps(audit.summary(), sort_keys=True))
    print('elapsed_including_audit_s:', round(time.perf_counter() - start, 3))
    print('stability_evaluation:', cluster.vcsm(configs))
    print('VCSM_R:', cluster.vcsm_r(configs))
    print('VCSM_CM:', cluster.vcsm_cm(configs))
    print('n_vehs:', len(cluster.veh_table.ids()))
    print('n_buses:', len(cluster.bus_table.ids()))
    if len(n_chs) > 4:
        print('avg_chs:', sum(n_chs[4:]) / len(n_chs[4:]))
        print('avg_stand_alones:', sum(n_savs[4:]) / len(n_savs[4:]))
    print('mmzca_same_root_parent_switches:', getattr(cluster, 'mmzca_parent_switches', 0))


if __name__ == '__main__':
    run()
