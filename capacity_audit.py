"""Read-only per-tick MMZCA diagnostics. No channel model or admission feedback."""
from collections import Counter
from math import ceil
import utils.util_helper as uhelp


class CapacityAudit:
    def __init__(self, config):
        self.cap = uhelp.cluster_limit(config)
        self.sizes = Counter()
        self.peak_by_kind = Counter()
        self.counts = Counter()
        self.peaks = Counter()
        self.last_tick = None

    def observe(self, cluster, config):
        """Call once after update_kernels, including all ticks for hard-limit checks."""
        if self.last_tick is not None and cluster.time <= self.last_tick:
            raise ValueError('Use one CapacityAudit per run and one observation per tick')
        self.last_tick = cluster.time
        cars, buses = cluster.veh_table, cluster.bus_table
        roots = buses.ids() | {n for n in cars.ids() if cars.values(n).get('cluster_head')}
        actual = {h: set() for h in roots}
        children = cluster._mmzca_children()
        for n in cars.ids() - roots:
            h = cluster._mmzca_root(n)
            if h is None:
                continue
            if h not in roots:
                raise RuntimeError(f'CM {n} has no live root at tick {cluster.time}')
            actual[h].add(n)
        for parent, ids in children.items():
            allowed = config.max_ch_members if parent in roots else config.max_rn_members
            if len(ids) > allowed:
                raise RuntimeError(f'Direct limit exceeded at {parent}, tick {cluster.time}')
        for h, members in actual.items():
            root = cluster._mmzca_record(h)
            if (root['cluster_members'] != children[h]
                    or root['sub_cluster_members'] != members - children[h]
                    or not children[h].issubset(members)):
                raise RuntimeError(f'Root membership discrepancy at {h}, tick {cluster.time}')
            n = len(members)
            if self.cap and n > self.cap:
                raise RuntimeError(f'Root {h} has {n} CMs at tick {cluster.time}')
            self.sizes[n] += 1
            kind = 'bus' if buses.values(h) is not None else 'ordinary'
            self.peak_by_kind[kind] = max(self.peak_by_kind[kind], n)

        # Count newly queued messages, including duplicates. Older in-flight
        # messages cannot have this delivery tick under a fixed positive delay.
        tx = Counter()
        for msg in cluster.kernel_messages:
            if msg['deliver_at'] != cluster.time + int(config.kernel_message_delay_ticks):
                continue
            h = cluster._mmzca_root(msg['sender'])
            tx[h] += 1
            payload = msg['payload']
            self.counts[msg['kind'] + '_messages'] += 1
            if msg['kind'] == 'hist':
                hist = payload['hist']
                self.peaks['histogram_entries_per_message'] = max(
                    self.peaks['histogram_entries_per_message'], len(hist))
                self.peaks['largest_bin_count'] = max(
                    self.peaks['largest_bin_count'], max(hist.values(), default=0))
            elif payload:
                # Check whether the advertised fixed-width encoding could
                # actually represent the values, even under delayed reports.
                bound = payload['k'] - 1
                vals = payload['rho_samples'] + payload['sigma_samples']
                if any(abs(v) > bound or not float(v).is_integer() for v in vals):
                    self.counts['sketch_messages_outside_code_range'] += 1
        self.peaks['kernel_and_hist_tx_per_root_tick'] = max(
            self.peaks['kernel_and_hist_tx_per_root_tick'], max(tx.values(), default=0))

        # A modeled slot request and reply each cross d links. No such
        # handshake is charged for legacy operation or same-root moves.
        admission = Counter()
        for h, d, granted in cluster.mmzca_admissions:
            self.counts['new_joins' if granted else 'root_denials'] += 1
            if self.cap:
                admission[h] += 2 * d
        self.counts['hypothetical_admission_frames'] += sum(admission.values())
        self.peaks['hypothetical_admission_frames_per_root_tick'] = max(
            self.peaks['hypothetical_admission_frames_per_root_tick'],
            max(admission.values(), default=0))
        # One beacon per current root and CM. Excludes SAs and other clusters.
        for h, members in actual.items():
            frames = 1 + len(members) + tx[h] + admission[h]
            self.peaks['modeled_frames_per_root_tick'] = max(
                self.peaks['modeled_frames_per_root_tick'], frames)

    def summary(self):
        samples = sum(self.sizes.values())
        cumulative, p95 = 0, None
        for n in sorted(self.sizes):
            cumulative += self.sizes[n]
            if cumulative >= ceil(0.95 * samples):
                p95 = n
                break
        return dict(
            total_cm_limit=self.cap or None, root_ticks=samples,
            peak_cms=max(self.sizes, default=0), p95_cms=p95,
            peak_cms_by_root_type=dict(self.peak_by_kind),
            root_ticks_at_limit=self.sizes[self.cap] if self.cap else None,
            root_ticks_over_35=sum(f for n, f in self.sizes.items() if n > 35),
            root_ticks_by_cm_count=dict(sorted(self.sizes.items())),
            root_denials=self.counts['root_denials'],
            messages_and_joins=dict(self.counts), peaks=dict(self.peaks))
