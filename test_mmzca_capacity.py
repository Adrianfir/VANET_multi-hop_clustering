"""Synthetic regression tests. Run as a standalone script with NumPy installed.

The admission, scoring, repair, kernel and main update functions come from
the project. Local fixtures stand in for unrelated dependencies, table
storage, rendering, geography, XML files and the SUMO vehicle trajectories.
"""
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest
import xml.dom.minidom as dom

import numpy as np
from options.constants import Inputs


class Records:
    def __init__(self, size):
        self.data = {}
    def set_item(self, key, value):
        self.data[key] = value
    def values(self, key):
        return self.data.get(key)
    def remove(self, key):
        self.data.pop(key)


class History(list):
    def __init__(self, key, value):
        super().__init__()
        self.append(key, value)
    def append(self, key, value):
        super().append(NS(key=key, value=value))
    @property
    def tail(self):
        return self[-1]


class Graph:
    def __init__(self):
        self.nodes = {}
    def add_node(self, key, **fields):
        self.nodes[key] = fields
    def remove_node(self, key):
        del self.nodes[key]
    def edges(self):
        return []
    def remove_edges_from(self, edges):
        pass


# Test distances use 100000 metres per degree along one artificial road.
doubles = {
    'networkx': NS(Graph=Graph), 'graph': NS(Graph=Graph), 'hash': NS(HashTable=Records),
    'utils.util_graph': NS(), 'linked_list': NS(LinkedList=History),
    'haversine': NS(Unit=NS(METERS=1), haversine=lambda a,b,unit: abs(a[1]-b[1])*100000),
    'folium': NS(), 'folium.plugins': NS(MarkerCluster=None), 'cv2': NS(),
    'selenium': NS(webdriver=None), 'selenium.webdriver.firefox.options': NS(Options=None),
    'selenium.webdriver.firefox.service': NS(Service=None), 'scipy': NS(spatial=None),
    'PIL': NS(Image=None),
}
with patch.dict(sys.modules, doubles):
    import utils.util as util
    import utils.util_helper as uh
    from data_cluster import DataTable
    from capacity_audit import CapacityAudit


def configuration(*args):
    with patch.object(dom, 'parse', return_value=dom.parseString('<net/>')):
        cfg = Inputs().parser.parse_args(list(args))
    cfg.start_time = 0
    return cfg


class Zone:
    n_cols = n_rows = 1
    lat_rows = [43., 44.]
    long_cols = [-80., -79.]
    def __init__(self, mode):
        self.zoning_mode = mode
        self.zone_hash = NS(ids=lambda: {mode + '_zone0'})
    def neighbor_zones(self, zone):
        return [zone]
    def understudied_area(self):
        return dict(min_long=-80., max_long=-79., min_lat=43., max_lat=44.)


def fixture(cfg, *frames):
    def timestep(positions):
        nodes = [f'<vehicle id="{name}" x="{-79.5+offset/100000}" y="43.8" '
                 'angle="0" speed="10" pos="0" lane="a_0"/>' for name,offset in positions.items()]
        return '<timestep>\n' + '\n'.join(nodes) + '\n</timestep>'
    cfg.sumo_trace = dom.parseString('<fcd-export>'+''.join(map(timestep, frames))+'</fcd-export>')
    return DataTable(cfg, {name:Zone(name[:3]) for name in ('micro','meso','macro')})


def promote(table, name, cfg):
    util.set_ch(name, table.veh_table, table.all_chs, table.stand_alone,
                table.zone_stand_alone, table.zone_ch, cfg)


def attach(t, cfg, name, parent):
    h = t._mmzca_root(parent)
    uh.attach_to_parent(h, parent, name, t.veh_table, t.bus_table, cfg,
                        t.time, set(), set(), t.stand_alone, t.zone_stand_alone, set())
    rec = t._mmzca_record(name)
    rec.update(path_bottleneck=0.5, committed_link_score=0.5)


def tick(t, cfg, audit):
    pre = t._snapshot_tvct_states()
    t.update(cfg)
    t.update_cluster(t.veh_table.ids(), cfg)
    t.stand_alones_cluster(cfg)
    t.update_kernels(cfg)
    t.record_mmzca_stability()
    t.update_tvct(pre)
    audit.observe(t, cfg)


class Tests(unittest.TestCase):
    def test_configuration(self):
        self.assertEqual(uh.cluster_limit(configuration()), 35)
        self.assertEqual(uh.cluster_limit(configuration('--max_cluster_members', '0')), 0)
        with self.assertRaises(ValueError):
            uh.cluster_limit(configuration('--max_cluster_members', '-2'))

    def test_total_vs_direct_at_35(self):
        for root in ['bus1', 'car0']:
            for cap in (0, 35):
                with self.subTest(root=root, cap=cap):
                    c = configuration('--max_cluster_members', str(cap))
                    t = fixture(c, {root:0, **{str(n):10 for n in range(36)}})
                    if root == 'car0':
                        promote(t, root, c)
                    for n in range(35):
                        attach(t,c,str(n),root if n < 20 else '0')
                    # CH and relay both have spare local slots.
                    if cap:
                        for parent in (root,'0'):
                            with self.assertRaises(uh.ClusterFull):
                                attach(t,c,'35',parent)
                        self.assertIn('35',t.stand_alone)
                        self.assertIsNone(t._mmzca_root('35'))
                    else:
                        attach(t,c,'35','0')
                    a = CapacityAudit(c)
                    a.observe(t,c)
                    self.assertEqual(a.summary()['peak_cms'], 35 if cap else 36)

    def test_all_depths_and_slot_release(self):
        c = configuration('--max_cluster_members','5')
        t = fixture(c, {'bus0':0, **{str(n):15 for n in range(1,8)}})
        for n in range(1,6):
            attach(t,c,str(n),'bus0' if n==1 else str(n-1))
        self.assertEqual(t._mmzca_record('5')['hop_count'],5)
        with self.assertRaisesRegex(ValueError, 'maximum hop'):
            attach(t,c,'6','5')
        with self.assertRaises(uh.ClusterFull):
            attach(t,c,'6','1')
        t._mmzca_detach_branch('4',c)
        attach(t,c,'6','1')
        attach(t,c,'7','bus0')
        a = CapacityAudit(c)
        a.observe(t,c)
        self.assertEqual(a.summary()['peak_cms'],5)

    def test_full_prior_root_fallback(self):
        c = configuration('--max_cluster_members','2')
        t = fixture(c, {'busA':0, 'busB':180, 'a':10,'b':20,'x':30})
        attach(t,c,'a','busA')
        attach(t,c,'b','a')
        t._mmzca_record('x').update(priority_ch='busA',priority_counter=2)
        self.assertTrue(t._mmzca_join_sa('x',c))
        self.assertEqual(t._mmzca_root('x'),'busB')
        self.assertEqual([r for r,d,ok in t.mmzca_admissions if not ok],['busA'])

    def test_full_reparent_with_subtree(self):
        c = configuration('--max_cluster_members','3')
        t = fixture(c, {'h':0,'a':10,'b':20,'d':30})
        promote(t,'h',c)
        attach(t,c,'a','h')
        attach(t,c,'b','h')
        attach(t,c,'d','a')
        for new_parent, depth in [('b',3),('h',2)]:
            self.assertTrue(uh.reparent_within_root('a',new_parent,t.veh_table,t.bus_table,
                                                   c,t.meso_zones,t.macro_zones,0.3))
            self.assertEqual(t._mmzca_record('d')['hop_count'],depth)
            CapacityAudit(c).observe(t,c)

    def test_local_limits_still_apply(self):
        c = configuration('--max_ch_members','1','--max_rn_members','1')
        t = fixture(c, {'bus0':0,'a':10,'b':20,'x':30})
        attach(t,c,'a','bus0')
        attach(t,c,'b','a')
        for parent in ('bus0','a'):
            with self.assertRaisesRegex(ValueError,'child capacity'):
                attach(t,c,'x',parent)
        self.assertTrue(t._mmzca_join_sa('x',c))
        self.assertEqual(t._mmzca_parent('x'),'b')

    def test_dense_tick_and_legacy(self):
        for cap in (35,0):
            c = configuration('--max_cluster_members',str(cap))
            crowd = {'bus0':0, **{str(n):n+1 for n in range(42)}}
            t = fixture(c, crowd, crowd, crowd, crowd, crowd, crowd)
            a = CapacityAudit(c)
            for _ in range(5):
                tick(t,c,a)
            stats = a.summary()
            self.assertEqual(stats['peak_cms'],35 if cap else 42)
            self.assertEqual(stats['root_denials'] > 0, bool(cap))
            self.assertGreater(stats['messages_and_joins']['hist_messages'],0)
            self.assertGreater(stats['messages_and_joins']['kernel_messages'],0)

    def test_duplicate_sketch_option(self):
        results = []
        frame = {'bus0':0, **{str(n):n+1 for n in range(35)}}
        for args in ([],['--deduplicate_kernel_messages']):
            c = configuration(*args)
            t = fixture(c, frame, frame, frame, frame)
            a = CapacityAudit(c)
            tick(t,c,a)
            peak = a.summary()['peaks']['modeled_frames_per_root_tick']
            self.assertEqual(a.summary()['messages_and_joins']['hist_messages'],35)
            self.assertEqual(a.summary()['messages_and_joins']['kernel_messages'],35 if args else 70)
            self.assertEqual(peak,176 if args else 211)
            for _ in range(2):
                tick(t,c,a)
            results.append({s:(t._mmzca_parent(s), t._mmzca_record(s)['kernel_descriptor'])
                            for s in t.veh_table.ids()})
        self.assertEqual(results[0],results[1])

    def test_audit_detects_incorrect_membership(self):
        c = configuration()
        t = fixture(c, {'bus0':0,'a':50,'b':60})
        attach(t,c,'a','bus0')
        attach(t,c,'b','a')
        t._mmzca_record('bus0')['sub_cluster_members'].clear()
        with self.assertRaisesRegex(RuntimeError,'discrepancy'):
            CapacityAudit(c).observe(t,c)

    def test_departures_with_xml(self):
        c = configuration('--max_cluster_members','3')
        first = {'busA':0,'a':220,'b':440,'c':660}
        t = fixture(c, first, {'busA':0,'b':440,'c':660,'d':20},{'b':440,'c':660,'d':20})
        for name,parent in [('a','busA'),('b','a'),('c','b')]:
            attach(t,c,name,parent)
        a = CapacityAudit(c)
        tick(t,c,a)
        self.assertEqual(t._mmzca_root('d'),'busA')
        self.assertIsNone(t._mmzca_root('b'))
        tick(t,c,a)
        self.assertNotIn('busA',t.bus_table.ids())
        self.assertIsNone(t._mmzca_root('d'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
