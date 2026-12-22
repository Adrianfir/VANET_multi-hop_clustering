"""Optional replay diagnostic. Run instead of main_capacity.py.

Counts proposed transmissions from vehicles within a distance of each active
vehicle. Writes the maximum per tick to stdout. No channel behavior or
feedback to clustering is introduced. Single-threaded diagnostic only.
"""
import os
from collections import Counter
from unittest.mock import patch
import numpy as np
import utils.util_helper as uh
import main_capacity
from capacity_audit import CapacityAudit

admission_senders = Counter()
original_attach = uh.attach_to_parent


def count_request_and_reply(root_id, parent_id, veh_id, veh_table, bus_table, config,
                            *args, **kwargs):
    if uh.cluster_limit(config):
        source, dest = veh_id, parent_id
        for _ in range(int(config.h_max)):
            # Request toward the root, then a grant or refusal along the reverse path.
            admission_senders[source] += 1
            admission_senders[dest] += 1
            if dest == root_id:
                break
            source, dest = dest, uh.get_parent(dest, veh_table, bus_table)
        else:
            raise RuntimeError('A simulated request did not reach the root')
    return original_attach(root_id, parent_id, veh_id, veh_table, bus_table, config,
                           *args, **kwargs)


class NeighborhoodAudit(CapacityAudit):
    def observe(self, cluster, config):
        super().observe(cluster, config)
        expected = sum(2*d for _,d,_ in cluster.mmzca_admissions) if self.cap else 0
        if sum(admission_senders.values()) != expected:
            raise RuntimeError('Inconsistent accounting of admission paths')
        ids = sorted(cluster.veh_table.ids() | cluster.bus_table.ids())
        if not ids:
            admission_senders.clear()
            return
        radius = float(os.environ.get('MMZCA_RADIUS_M', config.veh_trans_range))
        hz = int(os.environ.get('MMZCA_BEACON_HZ', '1'))
        if radius <= 0 or hz <= 0:
            raise ValueError('A positive radius and beacon rate are required')
        queued = Counter(m['sender'] for m in cluster.kernel_messages
                         if m['deliver_at'] == cluster.time + config.kernel_message_delay_ticks)
        tx = np.array([[hz, queued[n], admission_senders[n]] for n in ids], dtype=int)
        admission_senders.clear()
        y, x = np.radians([[cluster._mmzca_record(n)['lat'], cluster._mmzca_record(n)['long']]
                           for n in ids]).T
        best = None
        # Evaluate independent neighborhoods in blocks to bound memory use.
        for start in range(0, len(ids), 256):
            sl = slice(start, start+256)
            a = (np.sin((y[sl,None]-y[None,:])/2)**2 +
                 np.cos(y[sl,None])*np.cos(y[None,:])*np.sin((x[sl,None]-x[None,:])/2)**2)
            distance = 2*6371008.8*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            profile = (distance <= radius).astype(int) @ tx
            index = profile.sum(axis=1).argmax()
            demand = profile[index]
            if best is None or demand.sum() > best.sum():
                best = demand
        print('radio_tick total beacons kernel_and_hist admission:', cluster.time,
              int(best.sum()), *map(int, best))


if __name__ == '__main__':
    with patch.object(uh, 'attach_to_parent', count_request_and_reply), \
            patch.object(main_capacity, 'CapacityAudit', NeighborhoodAudit):
        main_capacity.run()
