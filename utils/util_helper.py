"""
This is the utils file including the small functions to add more functions for new_mmzca
"""
__author__: str = "Pouya 'Adrian' Firouzmakan"
__all__ = []



import numpy as np
import utils.util as util
hs = util.hs
from functools import lru_cache

def is_bus(node_id):
    # Match the SUMO ID convention used by DataTable.update().
    return isinstance(node_id, str) and 'bus' in node_id


def is_vehicle(node_id):
    return isinstance(node_id, str) and not is_bus(node_id)


def get_node_table(node_id, veh_table, bus_table):
    # The actual HashTable membership, not an ID naming convention, is
    # authoritative for data already present in the simulation.
    if bus_table.values(node_id) is not None:
        return bus_table
    return veh_table


def get_node_state(node_id, veh_table, bus_table):
    table = get_node_table(node_id, veh_table, bus_table)
    return table.values(node_id)

def sync_node_cluster_fields(node_id, veh_table, bus_table):
    """
    Keep legacy and generalized fields consistent without losing a committed
    MMZCA parent, depth, bottleneck, or kernel state.

    In particular, the legacy secondary_ch is the IMMEDIATE parent, not an
    assumption that the member is exactly two hops away from the root.
    """
    table = get_node_table(node_id, veh_table, bus_table)
    st = table.values(node_id)
    if st is None:
        return

    if table is bus_table or st.get('cluster_head') is True:
        st['root_ch'] = node_id
        st['parent_id'] = None
        st['parent_node'] = None
        st['hop_count'] = 0
        st['path_bottleneck'] = 0.0
        st['committed_link_score'] = None
        st['root_connection_valid'] = True
        st.setdefault('direct_children', set())
        return

    root_id = st.get('root_ch') or st.get('primary_ch')
    if root_id is None:
        reset_cluster_fields(node_id, veh_table, bus_table)
        return

    parent_id = (st.get('parent_node') or st.get('parent_id') or
                 st.get('secondary_ch') or root_id)
    st['root_ch'] = root_id
    st['primary_ch'] = root_id
    st['parent_node'] = parent_id
    st['parent_id'] = parent_id
    st['secondary_ch'] = None if parent_id == root_id else parent_id
    if st.get('hop_count') is None:
        parent = get_node_state(parent_id, veh_table, bus_table)
        parent_depth = parent.get('hop_count') if parent else None
        st['hop_count'] = (int(parent_depth) + 1
                           if parent_depth is not None else None)
    st.setdefault('direct_children', set())
    st.setdefault('root_connection_valid', False)
    st.setdefault('path_bottleneck', None)
    st.setdefault('committed_link_score', None)
    st['role'] = 'RN' if st['direct_children'] else 'CM'


def reset_cluster_fields(node_id, veh_table, bus_table):
    table = get_node_table(node_id, veh_table, bus_table)
    st = table.values(node_id)

    if st is not None and table is veh_table and st.get('cluster_head') is not True:
        st['primary_ch'] = None
        st['secondary_ch'] = None
        st['root_ch'] = None
        st['parent_id'] = None
        st['parent_node'] = None
        st['hop_count'] = None
        st['current_root_cost'] = None
        st['current_parent_cost'] = None
        st['path_bottleneck'] = None
        st['committed_link_score'] = None
        st['root_connection_valid'] = False
        st['kernel_descriptor'] = None
        st['direct_children'] = set()
        st['role'] = 'SA'

def is_rn(node_id, veh_table, bus_table):
    """
    RN = non-CH attached vehicle with at least one downstream sub-member.
    """
    if get_node_table(node_id, veh_table, bus_table) is bus_table:
        return False
    st = veh_table.values(node_id)
    return (st['cluster_head'] is False and
            st['primary_ch'] is not None and
            len(st.get('direct_children', set())) > 0)

def zone_index(zone_id):
    """
    Example:
      'mic_zone15' -> 15
      'mes_zone8'  -> 8
      'mac_zone103' -> 103
    """
    if zone_id is None:
        return None
    return int(zone_id.split('zone')[-1])

def zone_row_col(zone_id, zones_obj):
    """
    Return zero-based row, col in the corresponding zoning grid.
    """
    idx = zone_index(zone_id)
    if idx is None:
        return None, None
    row = idx // zones_obj.n_cols
    col = idx % zones_obj.n_cols
    return row, col

@lru_cache(maxsize=30000)
def zone_center(zone_id, zones_obj):
    """
    Return center (lat, long) of a zone.
    """
    if zone_id is None:
        return None, None
    z = zones_obj.zone_hash.values(zone_id)
    c_lat = 0.5 * (z['min_lat'] + z['max_lat'])
    c_long = 0.5 * (z['min_long'] + z['max_long'])
    return c_lat, c_long

def zone_grid_distance(zone_a, zone_b, zones_obj, mode='manhattan'):
    """
    Grid distance between two zones.
    mode:
      - 'manhattan'
      - 'chebyshev'
    """
    if zone_a is None or zone_b is None:
        return float('inf')

    ra, ca = zone_row_col(zone_a, zones_obj)
    rb, cb = zone_row_col(zone_b, zones_obj)

    if mode == 'chebyshev':
        return max(abs(ra - rb), abs(ca - cb))
    return abs(ra - rb) + abs(ca - cb)

def normalized_zone_distance(zone_a, zone_b, zones_obj, mode='manhattan'):
    d = zone_grid_distance(zone_a, zone_b, zones_obj, mode=mode)
    denom = max(zones_obj.n_rows + zones_obj.n_cols - 2, 1)
    return min(d / denom, 1.0)

def node_zone_fields(level):
    """
    level in {'micro', 'meso', 'macro'}
    """
    if level == 'micro':
        return 'micro_zone', 'prev_micro_zone'
    if level == 'meso':
        return 'meso_zone', 'prev_meso_zone'
    return 'macro_zone', 'prev_macro_zone'

def node_motion_vector_from_zones(node_id, veh_table, bus_table, zones_obj, level='macro'):
    """
    Construct a zone-induced motion vector using:
      previous zone center -> current position
    Returns a 2D vector in meters-like relative space.
    """
    st = get_node_state(node_id, veh_table, bus_table)
    zone_key, prev_zone_key = node_zone_fields(level)

    prev_zone = st.get(prev_zone_key)
    if prev_zone is None:
        return np.array([0.0, 0.0])

    prev_lat, prev_long = zone_center(prev_zone, zones_obj)
    cur_lat = st['lat']
    cur_long = st['long']

    # approximate directional components via haversine along lat/long axes
    dx = hs.haversine((prev_lat, prev_long), (prev_lat, cur_long), unit=hs.Unit.METERS)
    dy = hs.haversine((prev_lat, prev_long), (cur_lat, prev_long), unit=hs.Unit.METERS)

    if cur_long < prev_long:
        dx *= -1.0
    if cur_lat < prev_lat:
        dy *= -1.0

    return np.array([dx, dy], dtype=float)

def zotsim_angle(node_i, node_j, veh_table, bus_table, zones_obj, level='macro', eps=1e-9):
    """
    Returns ZOTSim as an angle in radians in [0, pi].
    """
    vi = node_motion_vector_from_zones(node_i, veh_table, bus_table, zones_obj, level=level)
    vj = node_motion_vector_from_zones(node_j, veh_table, bus_table, zones_obj, level=level)

    ni = np.linalg.norm(vi)
    nj = np.linalg.norm(vj)
    if ni < eps or nj < eps:
        return 0.5 * np.pi  # neutral fallback

    cos_sim = float(np.dot(vi, vj) / (ni * nj + eps))
    cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
    return float(np.arccos(cos_sim))


def zotsim_similarity(node_i, node_j, veh_table, bus_table, zones_obj, level='macro'):
    """
    Returns normalized similarity in [0,1] derived from ZOTSim angle:
        similarity = 1 - angle/pi
    """
    theta = zotsim_angle(node_i, node_j, veh_table, bus_table, zones_obj, level=level)
    return 1.0 - min(theta / np.pi, 1.0)


def zotsim_cost(node_i, node_j, veh_table, bus_table, zones_obj, level='macro'):
    """
    Returns normalized angular mismatch in [0,1]:
        cost = angle/pi
    """
    theta = zotsim_angle(node_i, node_j, veh_table, bus_table, zones_obj, level=level)
    return min(theta / np.pi, 1.0)

def get_root(node_id, veh_table, bus_table):
    st = get_node_state(node_id, veh_table, bus_table)

    if is_bus(node_id):
        return node_id
    if st['cluster_head'] is True:
        return node_id
    if st.get('root_ch') is not None:
        return st['root_ch']
    return st.get('primary_ch')

def get_hop_count(node_id, veh_table, bus_table):
    st = get_node_state(node_id, veh_table, bus_table)

    if is_bus(node_id):
        return 0
    if st['cluster_head'] is True:
        return 0
    return st.get('hop_count')

def candidate_root(candidate_id, veh_table, bus_table):
    return get_root(candidate_id, veh_table, bus_table)

def candidate_parent_hop(candidate_id, veh_table, bus_table):
    hc = get_hop_count(candidate_id, veh_table, bus_table)
    return float('inf') if hc is None else hc

def node_load(node_id, veh_table, bus_table):
    st = get_node_state(node_id, veh_table, bus_table)
    # Direct-child admission is bounded by direct capacity, not by a
    # transitive root membership list that may contain grandchildren.
    direct = st.get('direct_children')
    if direct is not None:
        return len(direct)
    return len(st.get('cluster_members', set()))

def normalized_node_load(node_id, veh_table, bus_table, config, is_root=False):
    load = node_load(node_id, veh_table, bus_table)
    cap = config.max_ch_members if is_root else config.max_rn_members
    cap = max(cap, 1)
    return min(load / cap, 1.0)

def direct_link_feasible(node_i, node_j, veh_table, bus_table):
    table_j = get_node_table(node_j, veh_table, bus_table)
    d = util.det_dist(node_i, veh_table, node_j, table_j)
    return d <= min(veh_table.values(node_i)['trans_range'],
                    table_j.values(node_j)['trans_range'])

def hierarchical_integrity_ok(veh_id, parent_id, root_id,
                              veh_table, bus_table,
                              micro_zones, meso_zones, macro_zones,
                              config):
    vi = veh_table.values(veh_id)
    vp = get_node_state(parent_id, veh_table, bus_table)
    vr = get_node_state(root_id, veh_table, bus_table)

    d_micro = zone_grid_distance(vi['micro_zone'], vp['micro_zone'], micro_zones, mode='chebyshev')
    d_meso = zone_grid_distance(vi['meso_zone'], vp['meso_zone'], meso_zones, mode='chebyshev')
    d_macro = zone_grid_distance(vi['macro_zone'], vr['macro_zone'], macro_zones, mode='chebyshev')

    return (d_micro <= config.micro_zone_max and
            d_meso <= config.meso_zone_max and
            d_macro <= config.macro_zone_max)

def hop_limit_ok(parent_id, veh_table, bus_table, config):
    """
    If veh attaches to parent_id, its hop_count becomes parent_hop + 1.
    """
    ph = get_hop_count(parent_id, veh_table, bus_table)
    if ph is None:
        return False
    return (ph + 1) <= config.h_max

def feasible_parent_for_root(veh_id, parent_id, root_id,
                             veh_table, bus_table,
                             micro_zones, meso_zones, macro_zones,
                             config):
    if not direct_link_feasible(veh_id, parent_id, veh_table, bus_table):
        return False

    if candidate_root(parent_id, veh_table, bus_table) != root_id:
        return False

    if not hierarchical_integrity_ok(veh_id, parent_id, root_id,
                                     veh_table, bus_table,
                                     micro_zones, meso_zones, macro_zones,
                                     config):
        return False

    if not hop_limit_ok(parent_id, veh_table, bus_table, config):
        return False

    return True

def normalized_speed_diff(node_i, node_j, veh_table, bus_table, eps=1e-6):
    si = veh_table.values(node_i)['speed']
    sj = get_node_state(node_j, veh_table, bus_table)['speed']
    denom = max(abs(si), abs(sj), eps)
    return min(abs(si - sj) / denom, 1.0)

def normalized_distance(node_i, node_j, veh_table, bus_table):
    table_j = get_node_table(node_j, veh_table, bus_table)
    d = util.det_dist(node_i, veh_table, node_j, table_j)
    denom = max(min(veh_table.values(node_i)['trans_range'],
                    table_j.values(node_j)['trans_range']), 1.0)
    return min(d / denom, 1.0)

def estimated_attach_hop_to_root(parent_id, veh_table, bus_table):
    ph = get_hop_count(parent_id, veh_table, bus_table)
    return float('inf') if ph is None else (ph + 1)

def normalized_hop_cost(hop_value, config):
    if hop_value in [None, float('inf')]:
        return 1.0
    return min(hop_value / max(config.h_max, 1), 1.0)

def root_cost(veh_id, root_id,
              veh_table, bus_table,
              meso_zones, macro_zones,
              config):
    """
    Root-level suitability using only dimensionless normalized terms:
      - meso directional mismatch
      - macro directional mismatch
      - macro-zone distance
      - normalized speed mismatch to root
      - root load
      - previous-root preference
      - DRU preference
    """
    vi = veh_table.values(veh_id)
    vr = get_node_state(root_id, veh_table, bus_table)

    # normalized angular mismatch terms in [0,1]
    mes_dir = zotsim_cost(veh_id, root_id, veh_table, bus_table, meso_zones, level='meso')
    mac_dir = zotsim_cost(veh_id, root_id, veh_table, bus_table, macro_zones, level='macro')

    # normalized macro-zone distance in [0,1]
    mac_dist = normalized_zone_distance(
        vi['macro_zone'], vr['macro_zone'],
        macro_zones, mode='manhattan'
    )

    # normalized speed mismatch in [0,1]
    speed_term = normalized_speed_diff(veh_id, root_id, veh_table, bus_table)

    # normalized load in [0,1]
    load_term = normalized_node_load(root_id, veh_table, bus_table, config, is_root=True)

    # bonuses
    prev_bonus = 1.0 if vi.get('priority_ch') == root_id and vi.get('priority_counter', 0) > 0 else 0.0
    dru_bonus = 1.0 if is_bus(root_id) else 0.0

    cost = (
        config.w_root_meso_dir * mes_dir +
        config.w_root_macro_dir * mac_dir +
        config.w_root_macro_dist * mac_dist +
        config.w_root_speed * speed_term +
        config.w_root_load * load_term -
        config.w_root_prev * prev_bonus -
        config.w_root_dru * dru_bonus
    )
    return float(cost)

def parent_cost(veh_id, parent_id,
                veh_table, bus_table,
                micro_zones,
                config):
    """
    Parent-level local suitability using only dimensionless normalized terms:
      - normalized micro angular mismatch
      - normalized speed mismatch
      - normalized distance
      - normalized hop depth
      - normalized parent load
    """
    micro_dir = zotsim_cost(veh_id, parent_id, veh_table, bus_table, micro_zones, level='micro')
    speed_term = normalized_speed_diff(veh_id, parent_id, veh_table, bus_table)
    dist_term = normalized_distance(veh_id, parent_id, veh_table, bus_table)
    hop_term = normalized_hop_cost(estimated_attach_hop_to_root(parent_id, veh_table, bus_table), config)
    load_term = normalized_node_load(parent_id, veh_table, bus_table, config, is_root=False)

    cost = (
        config.w_parent_micro_dir * micro_dir +
        config.w_parent_speed * speed_term +
        config.w_parent_dist * dist_term +
        config.w_parent_hop * hop_term +
        config.w_parent_load * load_term
    )
    return float(cost)

def distinct_roots_from_candidates(bus_candidates, ch_candidates, rn_candidates,
                                   veh_table, bus_table):
    roots = set()

    for b in bus_candidates:
        roots.add(b)

    for ch in ch_candidates:
        roots.add(ch)

    for rn in rn_candidates:
        r = candidate_root(rn, veh_table, bus_table)
        if r is not None:
            roots.add(r)

    return roots

def visible_parents_for_root(root_id, bus_candidates, ch_candidates, rn_candidates,
                             veh_table, bus_table):
    """
    Return visible candidates that lead to root_id.
    """
    parents = set()

    for b in bus_candidates:
        if b == root_id:
            parents.add(b)

    for ch in ch_candidates:
        if ch == root_id:
            parents.add(ch)

    for rn in rn_candidates:
        if candidate_root(rn, veh_table, bus_table) == root_id:
            parents.add(rn)

    return parents

def feasible_roots_and_parents(veh_id,
                               bus_candidates, ch_candidates, rn_candidates,
                               veh_table, bus_table,
                               micro_zones, meso_zones, macro_zones,
                               config):
    """
    Returns:
      dict[root_id] = set(feasible parent_ids leading to root_id)
    """
    roots = distinct_roots_from_candidates(bus_candidates, ch_candidates, rn_candidates,
                                           veh_table, bus_table)
    root_to_parents = {}

    for root_id in roots:
        parents = visible_parents_for_root(root_id, bus_candidates, ch_candidates, rn_candidates,
                                           veh_table, bus_table)
        feasible = set()
        for p in parents:
            if feasible_parent_for_root(veh_id, p, root_id,
                                        veh_table, bus_table,
                                        micro_zones, meso_zones, macro_zones,
                                        config):
                feasible.add(p)
        if len(feasible) > 0:
            root_to_parents[root_id] = feasible

    return root_to_parents


def switch_allowed(current_cost, new_cost, delta):
    if current_cost is None:
        return True
    return (new_cost + delta) < current_cost

def rn_utility(node_id, veh_table, bus_table,
               stand_alone, zone_stand_alone,
               micro_zones, meso_zones, macro_zones,
               config):
    """
    Clustering-oriented relay usefulness.
    Higher is better.
    """
    if is_bus(node_id):
        return -float('inf')

    st = veh_table.values(node_id)
    if st['cluster_head'] is True or st['primary_ch'] is None:
        return -float('inf')

    # SA-absorption gain: nearby unresolved SAs in neighbor macro zones
    nearby_sa = util.det_near_sa(node_id, veh_table, stand_alone, zone_stand_alone)
    sa_gain = len(nearby_sa)

    # Root gain: prefer nodes already attached to a real root with smaller hop
    root_gain = 1.0
    hop_term = get_hop_count(node_id, veh_table, bus_table)
    hop_penalty = normalized_hop_cost(hop_term, config)

    # Coherence gain: compare node with its root
    root_id = get_root(node_id, veh_table, bus_table)
    if root_id is None:
        coherence = 0.0
    else:
        mes_sim = zotsim_similarity(node_id, root_id, veh_table, bus_table, meso_zones, level='meso')
        mac_sim = zotsim_similarity(node_id, root_id, veh_table, bus_table, macro_zones, level='macro')
        coherence = 0.5 * (mes_sim + mac_sim)

    load_penalty = normalized_node_load(node_id, veh_table, bus_table, config, is_root=False)

    util_val = (
        config.w_rn_sa_gain * min(sa_gain / 10.0, 1.0) +
        config.w_rn_root_gain * root_gain +
        config.w_rn_coherence * coherence -
        config.w_rn_hop_penalty * hop_penalty -
        config.w_rn_load_penalty * load_penalty
    )
    return float(util_val)

def pch_score(veh_id, cand_id, near_sa,
              veh_table,
              micro_zones, meso_zones,
              config):
    """
    Higher is better.
    """
    if cand_id != veh_id and cand_id not in near_sa.get(veh_id, set()):
        return -float('inf')

    degree_term = min(len(near_sa.get(cand_id, set())) / 10.0, 1.0)
    dir_term = zotsim_similarity(veh_id, cand_id, veh_table, veh_table, micro_zones, level='micro')
    dist_term = normalized_distance(veh_id, cand_id, veh_table, veh_table)

    vi = veh_table.values(veh_id)
    vc = veh_table.values(cand_id)

    micro_zone_term = normalized_zone_distance(vi['micro_zone'], vc['micro_zone'], micro_zones, mode='chebyshev')
    meso_zone_term = normalized_zone_distance(vi['meso_zone'], vc['meso_zone'], meso_zones, mode='chebyshev')

    score = (
        config.w_pch_degree * degree_term +
        config.w_pch_micro_dir * dir_term -
        config.w_pch_dist * dist_term -
        config.w_pch_micro_zone * micro_zone_term -
        config.w_pch_meso_zone * meso_zone_term
    )
    return float(score)

def best_pch_for_sa(veh_id, near_sa,
                    veh_table,
                    micro_zones, meso_zones,
                    config):
    candidates = set(near_sa.get(veh_id, set())) | {veh_id}
    best_id = None
    best_score = -float('inf')

    for cand in candidates:
        if cand not in veh_table.ids():
            continue
        sc = pch_score(veh_id, cand, near_sa, veh_table, micro_zones, meso_zones, config)
        if sc > best_score:
            best_score = sc
            best_id = cand

    return best_id, best_score

def attach_to_parent(root_id, parent_id, veh_id,
                     veh_table, bus_table, config, sec,
                     bus_candidates, ch_candidates,
                     stand_alone, zone_stand_alone, other_vehs,
                     root_cost_value=None, parent_cost_value=None):
    """
    Commit a fresh SA attachment to a validated arbitrary-depth parent chain.

    Preserve the legacy membership tables. A move of an ALREADY ATTACHED CM
    requires an atomic subtree-reparent operation and is rejected here rather
    than silently corrupting its descendants or the cluster episode record.
    """
    member = veh_table.values(veh_id)
    root = get_node_state(root_id, veh_table, bus_table)
    parent = get_node_state(parent_id, veh_table, bus_table)
    if member is None or root is None or parent is None:
        raise ValueError('MMZCA attachment references a missing node')
    if veh_id in (root_id, parent_id):
        raise ValueError('A member cannot be its own root or parent')
    if get_node_table(root_id, veh_table, bus_table) is not bus_table and not root.get('cluster_head'):
        raise ValueError('Selected root is not a current CH')
    if (member.get('primary_ch') is not None or member.get('parent_node') is not None
            or member.get('parent_id') is not None):
        raise ValueError('A currently attached member needs atomic subtree reparenting')

    # Validate the entire parent chain, not just a presumed two-hop RN.
    seen = {veh_id}
    cursor = parent_id
    while cursor != root_id:
        if cursor in seen:
            raise ValueError('Cycle detected in the chosen parent chain')
        seen.add(cursor)
        node = get_node_state(cursor, veh_table, bus_table)
        if (node is None or node.get('root_connection_valid') is False or
                get_root(cursor, veh_table, bus_table) != root_id):
            raise ValueError('Parent chain is not root-connected')
        cursor = get_parent(cursor, veh_table, bus_table)
        if cursor is None:
            raise ValueError('Parent chain does not reach its root')

    parent_depth = get_hop_count(parent_id, veh_table, bus_table)
    if parent_depth is None or int(parent_depth) + 1 > int(config.h_max):
        raise ValueError('Attachment violates the MMZCA maximum hop count')
    capacity = (config.max_ch_members if parent_id == root_id
                else config.max_rn_members)
    children = parent.get('direct_children', set())
    if len(children) >= int(capacity) and veh_id not in children:
        raise ValueError('The selected parent has reached its child capacity')

    # direct attachment to root
    if parent_id == root_id:
        bus_table, veh_table, stand_alone, zone_stand_alone = util.add_member(
            root_id, bus_table, veh_id, veh_table, config, parent_cost_value, sec,
            bus_candidates, ch_candidates, stand_alone, zone_stand_alone, other_vehs
        )
        veh_table.values(veh_id)['root_ch'] = root_id
        veh_table.values(veh_id)['parent_node'] = parent_id
        veh_table.values(veh_id)['hop_count'] = 1
    else:
        bus_table, veh_table, stand_alone, zone_stand_alone = util.add_sub_member(
            root_id, bus_table, veh_id, parent_id, veh_table, config, parent_cost_value, sec,
            bus_candidates, ch_candidates, stand_alone, zone_stand_alone, other_vehs
        )
        veh_table.values(veh_id)['root_ch'] = root_id
        veh_table.values(veh_id)['parent_node'] = parent_id
        veh_table.values(veh_id)['hop_count'] = int(parent_depth) + 1

    veh_table.values(veh_id)['primary_ch'] = root_id
    veh_table.values(veh_id)['secondary_ch'] = None if parent_id == root_id else parent_id
    veh_table.values(veh_id)['parent_id'] = parent_id
    veh_table.values(veh_id)['current_root_cost'] = root_cost_value
    veh_table.values(veh_id)['current_parent_cost'] = parent_cost_value
    veh_table.values(veh_id)['path_bottleneck'] = None
    veh_table.values(veh_id)['committed_link_score'] = None
    veh_table.values(veh_id)['kernel_descriptor'] = None
    veh_table.values(veh_id)['kernel_root_incarnation'] = root.get('kernel_root_incarnation')
    veh_table.values(veh_id)['root_connection_valid'] = True
    parent.setdefault('direct_children', set()).add(veh_id)
    veh_table.values(veh_id)['unresolved_start_macro_zone'] = None

    return bus_table, veh_table, stand_alone, zone_stand_alone


def reparent_within_root(veh_id, new_parent_id, veh_table, bus_table,
                         config, meso_zones, macro_zones, new_parent_cost,
                         child_map=None):
    """Atomically change an attached CM's parent while preserving its root.

    Validation finishes BEFORE any mutation.  The entire descendant subtree
    moves with the member, without detachment, cluster-record interruption,
    or an SA/CH transition.  Throws ValueError for an invalid proposed move.
    The caller must have already checked the *improvement* against hysteresis.
    """
    member = veh_table.values(veh_id)
    if member is None or member.get('cluster_head') is True:
        raise ValueError('Only attached ordinary CMs may switch parents')
    root_id = member.get('root_ch') or member.get('primary_ch')
    old_parent_id = get_parent(veh_id, veh_table, bus_table)
    if root_id is None or old_parent_id is None:
        raise ValueError('The member must have an existing valid root affiliation')
    if new_parent_id == old_parent_id:
        return False
    root = get_node_state(root_id, veh_table, bus_table)
    old_parent = get_node_state(old_parent_id, veh_table, bus_table)
    new_parent = get_node_state(new_parent_id, veh_table, bus_table)
    if not all(x is not None for x in (root, old_parent, new_parent)):
        raise ValueError('Root or parent has departed')
    if (get_root(new_parent_id, veh_table, bus_table) != root_id or
            (new_parent_id != root_id and new_parent.get('root_connection_valid') is not True)):
        raise ValueError('Elective switching across roots is prohibited')
    if new_parent.get('admit_children') is False:
        raise ValueError('New parent does not admit children')

    # Derive current actual immediate-child edges; do not trust transitive
    # legacy sub_cluster_members as a hierarchy or capacity measure.
    if child_map is None:
        child_map = {x: set() for x in veh_table.ids() | bus_table.ids()}
        for node_id in veh_table.ids():
            node = veh_table.values(node_id)
            if node.get('cluster_head') is True:
                continue
            parent = (node.get('parent_node') or node.get('parent_id') or
                      node.get('secondary_ch') or node.get('primary_ch'))
            if parent in child_map:
                child_map[parent].add(node_id)

    # Validate the whole committed subtree, including its relative depths.
    subtree, relative_depth, stack = [], {}, [(veh_id, 0)]
    while stack:
        node_id, rel = stack.pop()
        if node_id in relative_depth:
            raise ValueError('Cycle in existing subtree')
        node = veh_table.values(node_id)
        if node is None or get_root(node_id, veh_table, bus_table) != root_id:
            raise ValueError('Existing subtree is not root-consistent')
        # The move must not silently repair a previously broken hierarchy.
        try:
            expected = int(member['hop_count']) + rel
            if node.get('hop_count') != expected:
                raise ValueError('Existing subtree has inconsistent hop depths')
        except (TypeError, KeyError):
            raise ValueError('Existing subtree has missing hop depth')
        relative_depth[node_id] = rel
        subtree.append(node_id)
        stack.extend((child, rel + 1) for child in child_map.get(node_id, ()))
    if new_parent_id in relative_depth:
        raise ValueError('Reparenting to oneself or a descendant creates a cycle')

    # Validate the candidate's upstream path, including correct depth and
    # physically feasible links. No remote/root membership list is assumed.
    seen, cur = set(relative_depth), new_parent_id
    while cur != root_id:
        if cur in seen:
            raise ValueError("Candidate's ancestry intersects the moved subtree")
        seen.add(cur)
        state = get_node_state(cur, veh_table, bus_table)
        if (state is None or state.get('root_connection_valid') is not True or
                get_root(cur, veh_table, bus_table) != root_id):
            raise ValueError('New parent lacks a valid root connection')
        parent_id = get_parent(cur, veh_table, bus_table)
        parent = get_node_state(parent_id, veh_table, bus_table)
        if parent is None or state.get('hop_count') != parent.get('hop_count', 0) + 1:
            raise ValueError('Invalid candidate upstream depth')
        parent_table = get_node_table(parent_id, veh_table, bus_table)
        state_table = get_node_table(cur, veh_table, bus_table)
        if util.det_dist(cur, state_table, parent_id, parent_table) > min(
                float(state['trans_range']), float(parent['trans_range'])):
            raise ValueError('Candidate upstream link is no longer feasible')
        cur = parent_id
    if root.get('cluster_head') is not True and get_node_table(root_id, veh_table, bus_table) is not bus_table:
        raise ValueError('The committed root has lost CH status')

    depth = int(new_parent['hop_count']) + 1
    if depth + max(relative_depth.values()) > int(config.h_max):
        raise ValueError('Moving this subtree exceeds the maximum hop count')
    limit = int(config.max_ch_members if new_parent_id == root_id
                else config.max_rn_members)
    if len(child_map[new_parent_id]) >= limit:
        raise ValueError('The new parent is full')
    link = util.mmzca_physical_link(veh_id, new_parent_id,
                                  veh_table, get_node_table(new_parent_id, veh_table, bus_table),
                                  meso_zones, macro_zones, config)
    if link is None:
        raise ValueError('Proposed new parent link is not physically feasible')

    # Compute every future bottleneck before touching ANY committed state.
    upstream_Q = (0.0 if new_parent_id == root_id
                  else new_parent.get('path_bottleneck'))
    if upstream_Q is None:
        raise ValueError('New parent has no verified upstream bottleneck')
    prospective_Q = {}
    for node_id in sorted(subtree, key=lambda n: relative_depth[n]):
        node = veh_table.values(node_id)
        if node_id == veh_id:
            parent_Q, L = float(upstream_Q), float(link['L'])
        else:
            parent_id = get_parent(node_id, veh_table, bus_table)
            if parent_id not in prospective_Q:
                raise ValueError('Subtree has an inconsistent parent order')
            parent_Q, L = prospective_Q[parent_id], node.get('committed_link_score')
            if L is None:
                raise ValueError('Descendant lacks a committed physical link score')
            parent = get_node_state(parent_id, veh_table, bus_table)
            if (parent is None or util.det_dist(node_id, veh_table, parent_id, veh_table)
                    > min(float(node['trans_range']), float(parent['trans_range']))):
                raise ValueError('Descendant has an invalid physical link')
        prospective_Q[node_id] = max(float(parent_Q), float(L))

    # Synchronous simulator commit: there is no externally visible intermediate
    # tree state. All expected validation errors have already been raised.
    old_parent.setdefault('direct_children', set()).discard(veh_id)
    new_parent.setdefault('direct_children', set()).add(veh_id)
    if old_parent_id == root_id:
        root.setdefault('cluster_members', set()).discard(veh_id)
        root.setdefault('gates', {}).pop(veh_id, None)
    else:
        old_parent.setdefault('sub_cluster_members', set()).discard(veh_id)
    if new_parent_id == root_id:
        root.setdefault('cluster_members', set()).add(veh_id)
        root.setdefault('sub_cluster_members', set()).discard(veh_id)
        root.setdefault('gates', {})[veh_id] = set(member.get('other_chs', ()))
    else:
        new_parent.setdefault('sub_cluster_members', set()).add(veh_id)
        root.setdefault('sub_cluster_members', set()).add(veh_id)
    if old_parent_id != root_id and new_parent_id == root_id:
        root.setdefault('sub_cluster_members', set()).discard(veh_id)
    # The previously accepted histogram of the moved child belongs to its old
    # parent and must not contribute to its next kernel aggregation.
    old_parent.setdefault('kernel_child_reports', {}).pop(veh_id, None)
    old_parent.setdefault('kernel_known_children', set()).discard(veh_id)
    old_parent['kernel_last_signature'] = None
    new_parent.setdefault('kernel_child_reports', {}).pop(veh_id, None)
    new_parent.setdefault('kernel_known_children', set()).discard(veh_id)
    new_parent['kernel_last_signature'] = None
    for p_id in (old_parent_id, new_parent_id):
        p = get_node_state(p_id, veh_table, bus_table)
        if p_id != root_id and p.get('role') != 'CH':
            p['role'] = 'RN' if p.get('direct_children') else 'CM'
    root['gate_chs'] = set().union(*(
        set(xs) for xs in root.get('gates', {}).values()
    )) if root.get('gates') else set()

    member['parent_node'] = new_parent_id
    member['parent_id'] = new_parent_id
    member['secondary_ch'] = None if new_parent_id == root_id else new_parent_id
    member['committed_link_score'] = float(link['L'])
    member['current_parent_cost'] = float(new_parent_cost)
    member['role'] = 'RN' if child_map.get(veh_id) else 'CM'
    epoch = root.get('kernel_root_incarnation')
    for node_id in sorted(subtree, key=lambda n: relative_depth[n]):
        st = veh_table.values(node_id)
        st['hop_count'] = depth + relative_depth[node_id]
        st['root_ch'] = root_id
        st['primary_ch'] = root_id
        st['root_connection_valid'] = True
        st['kernel_root_incarnation'] = epoch
        st['path_bottleneck'] = prospective_Q[node_id]
        st['kernel_last_signature'] = None  # force updated subtree hist versions
    # Retain the same root-based CM residence episode, but record the changed
    # immediate relay in the existing optional legacy metadata.
    record = member.get('cluster_record')
    if record is not None and getattr(record, 'tail', None) is not None:
        fields = record.tail.value
        if isinstance(fields, dict) and isinstance(fields.get('secondary_ch'), list):
            fields['secondary_ch'].append(None if new_parent_id == root_id else new_parent_id)
    return True


def detach_from_current_cluster(veh_id, veh_table, bus_table, config,
                                stand_alone, zone_stand_alone):
    """
    Generic detach wrapper.
    """
    st = veh_table.values(veh_id)
    root_id = get_root(veh_id, veh_table, bus_table)
    parent_id = get_parent(veh_id, veh_table, bus_table)

    if root_id is None or parent_id is None:
        return veh_table, bus_table, stand_alone, zone_stand_alone

    if parent_id == root_id:
        veh_table, bus_table, stand_alone, zone_stand_alone = util.remove_member(
            veh_id, root_id, veh_table, bus_table, config, stand_alone, zone_stand_alone
        )
    else:
        veh_table, bus_table, stand_alone, zone_stand_alone = util.remove_sub_member(
            veh_id, parent_id, root_id, veh_table, bus_table, config, stand_alone, zone_stand_alone
        )

    reset_cluster_fields(veh_id, veh_table, bus_table)
    veh_table.values(veh_id)['unresolved_start_macro_zone'] = veh_table.values(veh_id)['macro_zone']
    return veh_table, bus_table, stand_alone, zone_stand_alone

def choose_best_root(veh_id, root_to_parents,
                     veh_table, bus_table,
                     meso_zones, macro_zones,
                     config):
    """
    Returns best root and its cost.
    """
    best_root = None
    best_cost = float('inf')

    for root_id in root_to_parents.keys():
        c = root_cost(veh_id, root_id, veh_table, bus_table, meso_zones, macro_zones, config)
        if c < best_cost:
            best_cost = c
            best_root = root_id

    return best_root, best_cost

def choose_best_parent_for_root(veh_id, root_id, candidate_parents,
                                veh_table, bus_table,
                                micro_zones,
                                config):
    best_parent = None
    best_cost = float('inf')

    for p in candidate_parents:
        c = parent_cost(veh_id, p, veh_table, bus_table, micro_zones, config)
        if c < best_cost:
            best_cost = c
            best_parent = p

    return best_parent, best_cost

def get_parent(node_id, veh_table, bus_table):
    st = get_node_state(node_id, veh_table, bus_table)

    if get_node_table(node_id, veh_table, bus_table) is bus_table:
        return None
    if st['cluster_head'] is True:
        return None
    if st.get('parent_node') is not None:
        return st['parent_node']
    if st.get('parent_id') is not None:
        return st['parent_id']
    if st.get('secondary_ch') is not None:
        return st['secondary_ch']
    return st.get('primary_ch')

def candidate_type(node_id, veh_table, bus_table):
    if get_node_table(node_id, veh_table, bus_table) is bus_table:
        return 'root'
    st = veh_table.values(node_id)
    if st['cluster_head'] is True:
        return 'root'
    return 'rn'

def rn_reported_score(rn_id, veh_table, default_value=1.0):
    """
    Score RN advertises from the time it joined its current cluster.
    Uses cluster_record tail ef as compatibility proxy.
    """
    if rn_id not in veh_table.ids():
        return default_value

    tail = veh_table.values(rn_id).get('cluster_record', None)
    if tail is None or tail.tail is None:
        return default_value

    ef_val = tail.tail.value.get('ef', None)
    if ef_val is None:
        return default_value

    return float(ef_val)

def join_cost_for_candidate(veh_id, cand_id,
                            veh_table, bus_table,
                            micro_zones, meso_zones, macro_zones,
                            config):
    """
    One-step join score:
      - root CH / bus: use C_root
      - RN: weighted sum of local C_parent and RN's reported score
    """
    ctype = candidate_type(cand_id, veh_table, bus_table)

    if ctype == 'root':
        return root_cost(
            veh_id, cand_id,
            veh_table, bus_table,
            meso_zones, macro_zones,
            config
        )

    # RN case
    local_parent = parent_cost(
        veh_id, cand_id,
        veh_table, bus_table,
        micro_zones,
        config
    )
    reported = rn_reported_score(cand_id, veh_table, default_value=1.0)

    return float(
        config.lambda_rn * local_parent +
        (1.0 - config.lambda_rn) * reported
    )

def feasible_visible_candidate(veh_id, cand_id,
                               veh_table, bus_table,
                               micro_zones, meso_zones, macro_zones,
                               config):
    """
    Root candidates:
      - direct link feasible
      - optional light integrity checks

    RN candidates:
      - direct link feasible
      - same checks
      - hop limit feasible through RN
    """
    if not direct_link_feasible(veh_id, cand_id, veh_table, bus_table):
        return False

    ctype = candidate_type(cand_id, veh_table, bus_table)

    if ctype == 'root':
        root_id = cand_id
        parent_id = cand_id
    else:
        root_id = get_root(cand_id, veh_table, bus_table)
        parent_id = cand_id
        if root_id is None:
            return False

    # keep your integrity logic here for now
    if not hierarchical_integrity_ok(
        veh_id, parent_id, root_id,
        veh_table, bus_table,
        micro_zones, meso_zones, macro_zones,
        config
    ):
        return False

    if ctype == 'rn':
        if not hop_limit_ok(cand_id, veh_table, bus_table, config):
            return False

    return True

def priority_visible_candidates(veh_id, bus_candidates, ch_candidates, rn_candidates, veh_table):
    """
    Restrict visible candidates to the previous root cluster during priority window.
    """
    pr = veh_table.values(veh_id).get('priority_ch')
    pc = veh_table.values(veh_id).get('priority_counter', 0)

    if pr is None or pc <= 0:
        return bus_candidates, ch_candidates, rn_candidates

    new_bus = set()
    new_ch = set()
    new_rn = set()

    for b in bus_candidates:
        if b == pr:
            new_bus.add(b)

    for ch in ch_candidates:
        if ch == pr:
            new_ch.add(ch)

    for rn in rn_candidates:
        if veh_table.values(rn)['primary_ch'] == pr:
            new_rn.add(rn)

    if len(new_bus) + len(new_ch) + len(new_rn) > 0:
        return new_bus, new_ch, new_rn

    return bus_candidates, ch_candidates, rn_candidates

def choose_best_visible_candidate(veh_id,
                                  bus_candidates, ch_candidates, rn_candidates,
                                  veh_table, bus_table,
                                  micro_zones, meso_zones, macro_zones,
                                  config):
    best_cand = None
    best_cost = float('inf')

    all_candidates = list(bus_candidates | ch_candidates | rn_candidates)

    for cand in all_candidates:
        if not feasible_visible_candidate(
            veh_id, cand,
            veh_table, bus_table,
            micro_zones, meso_zones, macro_zones,
            config
        ):
            continue

        c = join_cost_for_candidate(
            veh_id, cand,
            veh_table, bus_table,
            micro_zones, meso_zones, macro_zones,
            config
        )

        if c < best_cost:
            best_cost = c
            best_cand = cand

    return best_cand, best_cost

def intra_cluster_switch_allowed(veh_id, new_cand_id, veh_table, bus_table):
    """
    Allow switch only inside the same root cluster.
    """
    current_root = get_root(veh_id, veh_table, bus_table)

    if current_root is None:
        return True

    ctype = candidate_type(new_cand_id, veh_table, bus_table)
    if ctype == 'root':
        new_root = new_cand_id
    else:
        new_root = get_root(new_cand_id, veh_table, bus_table)

    return new_root == current_root


# ---------------------------------------------------------------------------
# DHCV forest construction/commit. Existing MMZCA functions remain untouched.
# ---------------------------------------------------------------------------

def dhcv_bfs(root, graph, allowed, depth_limit, cost=None):
    """Rooted, cycle-free, <=D-hop tree over currently unassigned nodes."""
    from collections import deque
    allowed = set(allowed)
    if root not in allowed:
        return {}
    discovered = {root: (root, None, 0)}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        depth = discovered[parent][2]
        if depth >= depth_limit:
            continue
        neighbors = sorted((j for j in graph.get(parent, ()) if j in allowed
                            and j not in discovered),
                           key=lambda j: ((cost(parent, j) if cost else 0.0), str(j)))
        for j in neighbors:
            if j in discovered:
                continue
            discovered[j] = (root, parent, depth+1)
            queue.append(j)
    return discovered


def dhcv_form_forest(active_ids, graph, pch_ranks, veh_table, depth_limit,
                     cnn_chains=None, retained_plan=None, forbidden_parents=(),
                     isolated_policy='paper_ch'):
    """Reconstruct DHCV's CNN/PCH elections as a nonoverlapping D-hop forest.

    Paper-derived rules: own PCH0, minimum-RM CNN chain, running maximum-degree
    PCH with speed tie-break (computed by dhcv_relative_max), ordered prior
    PCH choices, CNN1's established CH, subtree preservation (Exceptions 1-3).

    Reconstruction choices NOT stated by the paper: simultaneous conflicting
    PCH nominations are arbitrated deterministically (support, degree, speed,
    ID); nodes without a feasible CNN/PCH path become singleton CHs in the
    default CH/CM-only representation. This does not create CM coverage.

    Never search arbitrary physical graph paths: all newly formed branches
    follow one of the originating vehicle's selected CNN prefixes. Existing
    branches may be reached through a nominated CNN node already affiliated
    with another root (Exception 2). D-hop and no-cycle rules are enforced.

    At VI maintenance, retained_plan contains the existing valid/grace forest;
    its assignments cannot change during selective recovery. Invalid-grace
    parents are forbidden for new attachments.
    """
    pending_ids = set(active_ids)
    original = dict(retained_plan or {})
    plan = dict(original)
    locked = set(original)
    blocked = set(forbidden_parents)
    chain = cnn_chains or {}
    D = int(depth_limit)
    if D < 1:
        raise ValueError('DHCV requires D >= 1')
    if pending_ids & locked:
        raise ValueError('DHCV recovery and retained assignments overlap')
    if not pending_ids:
        return plan
    if isolated_policy not in ('paper_ch', 'sa'):
        raise ValueError('Invalid DHCV isolated_policy: ' + str(isolated_policy))

    def degree(i):
        return len(graph.get(i, ()))

    def ordering(i):
        st = veh_table.values(i)
        return (-degree(i), float(st.get('speed', float('inf'))) if st else float('inf'), str(i))

    support = {}
    for i in pending_ids:
        rank = pch_ranks.get(i, (i,))
        if rank:
            support[rank[0]] = support.get(rank[0], 0) + 1

    def root_order(i):
        return (-support.get(i, 0),) + ordering(i)

    def propose_prefix(origin, anchor, allow_new_root):
        """Tentatively install the OWN CNN prefix up to anchor, atomically.

        The anchor may already be a CH OR an attached CM; in the second case
        its existing root is inherited, implementing Exception 2 where a
        preferred PCH is itself a member of another D-hop cluster.
        """
        nodes = chain.get(origin, (origin,))
        if not nodes or anchor not in nodes:
            return None
        prefix = list(nodes[:nodes.index(anchor) + 1])
        if len(prefix) - 1 > D:
            return None
        if any(v not in graph.get(u, ()) for u, v in zip(prefix, prefix[1:])):
            return None
        proposed = {}
        if anchor in plan:
            root = plan[anchor][0]
            # Grace nodes are never acceptable targets for new affiliations.
            if anchor in blocked:
                return None
        elif allow_new_root and anchor in pending_ids and anchor not in blocked:
            root = anchor
            proposed[anchor] = (anchor, None, 0)
        else:
            return None
        for idx in range(len(prefix) - 2, -1, -1):
            node, parent = prefix[idx], prefix[idx+1]
            if parent in blocked:
                return None
            ps = proposed.get(parent, plan.get(parent))
            if ps is None or ps[0] != root:
                return None
            dep = ps[2] + 1
            if dep > D:
                return None
            if node in plan:
                # Existing committed assignments are immutable; they may have
                # a different parent path, but must reach the same root.
                if plan[node][0] != root:
                    return None
            elif node in pending_ids:
                proposed[node] = (root, parent, dep)
            else:
                return None
        if origin in plan or origin not in proposed:
            return None
        # Do not elect a root with no CM at the proposal stage. Exception 3
        # and the terminal CH/CM singleton convention handle that case later.
        if anchor not in plan and len(proposed) == 1:
            return None
        return proposed

    # First try distinct PCH history entries in the published preference
    # order. A nominated candidate already affiliated as a CM can be an
    # anchor; earlier versions incorrectly demanded it be an unassigned CH.
    rounds = max((len(pch_ranks.get(i, (i,))) for i in pending_ids), default=0)
    for preference_index in range(rounds):
        pool = []
        for i in pending_ids - set(plan):
            ranks = pch_ranks.get(i, (i,))
            if preference_index >= len(ranks):
                continue
            candidate = ranks[preference_index]
            if candidate not in chain.get(i, ()):
                continue
            pool.append((candidate, i))
        pool.sort(key=lambda pair: (0 if pair[0] in plan else 1,
                                     root_order(pair[0]),
                                     len(chain.get(pair[1], ())), str(pair[1])))
        for candidate, i in pool:
            if i in plan:
                continue
            proposed = propose_prefix(i, candidate, allow_new_root=True)
            if proposed:
                plan.update(proposed)

    # Exception 1: reach the CH of the already-attached CNN1. Repeat because
    # the preceding iteration may have just installed a different CNN branch.
    for _ in range(D + 1):
        any_change = False
        for i in sorted(pending_ids - set(plan)):
            path = chain.get(i, (i,))
            if len(path) < 2:
                continue
            j = path[1]
            if j in plan and j not in blocked and j in graph.get(i, ()):
                r, _, dep = plan[j]
                if dep + 1 <= D:
                    plan[i] = (r, j, dep + 1)
                    any_change = True
        if not any_change:
            break

    # Exception 3: childless root / otherwise unresolved node attempts CNN1.
    # If CNN1 is also unresolved, the paper does not specify arbitration;
    # deterministically elect CNN1, rather than making two isolated CHs.
    for i in sorted(pending_ids - set(plan), key=root_order):
        if i in plan:
            continue
        path = chain.get(i, (i,))
        if len(path) < 2:
            continue
        j = path[1]
        if j in blocked or j not in graph.get(i, ()):
            continue
        if j in plan:
            r, _, dep = plan[j]
            if dep + 1 <= D:
                plan[i] = (r, j, dep + 1)
        elif j in pending_ids:
            plan[j] = (j, None, 0)
            plan[i] = (j, j, 1)

    # Paper states every vehicle is CH or CM within D hops. If no admissible
    # path remains, use a singleton CH, explicitly a reconstruction decision.
    # With 'sa' we omit these isolated nodes for a non-paper ablation only.
    if isolated_policy == 'paper_ch':
        for i in sorted(pending_ids - set(plan)):
            plan[i] = (i, None, 0)

    def children_of(head):
        return [i for i, (root, parent, _) in plan.items()
                if root == head and i != head]

    # Reconcile all newly created singleton CHs. The earlier construction
    # made this pass *before* representing unresolved nodes, so it could miss
    # valid CNN1->CH affiliations and leave too many singleton CHs.
    # Every successful merge strictly lowers the number of roots.
    for _ in range(len(pending_ids) + 1):
        merged = False
        roots = sorted((i for i in pending_ids if i in plan and plan[i] == (i, None, 0)),
                       key=root_order)
        # Childless CHs first (Exception 3); then CH/CM collision resolution
        # (Exception 2) if a nominated head prefers another cluster.
        roots.sort(key=lambda h: (bool(children_of(h)), root_order(h)))
        for head in roots:
            if head not in plan or plan[head] != (head, None, 0) or head in locked:
                continue
            path = chain.get(head, (head,))
            if len(path) < 2:
                continue
            j = path[1]
            if j not in plan or j in blocked or j not in graph.get(head, ()):
                continue
            other_root, _, parent_depth = plan[j]
            if other_root == head:
                continue
            members = children_of(head)
            if members and (not pch_ranks.get(head) or pch_ranks[head][0] == head):
                # Only Exception 3 permits unconditional childless CH demotion;
                # whole-tree Exception 2 requires a different nominated PCH.
                continue
            subtree = [head] + members
            if any(n in locked for n in subtree) or j in subtree:
                continue
            max_rel_depth = max(plan[n][2] for n in subtree)
            if parent_depth + 1 + max_rel_depth > D:
                continue
            # Atomically reparent the entire subtree; existing parent links
            # remain physical and root depths are translated uniformly.
            for n in subtree:
                _, old_parent, depth = plan[n]
                plan[n] = (other_root, j if n == head else old_parent,
                           parent_depth + 1 + depth)
            merged = True
            break  # recompute children and root ordering after each merge
        if not merged:
            break
    else:
        raise AssertionError('DHCV reconciliation did not terminate')

    for i in locked:
        if plan.get(i) != original[i]:
            raise AssertionError('DHCV VI recovery modified a retained node ' + str(i))
    if set(plan) - (pending_ids | locked):
        raise AssertionError('DHCV forest included an unexpected node')
    if isolated_policy == 'paper_ch' and not pending_ids <= set(plan):
        raise AssertionError('Unassigned active node in CH/CM-only mode')
    return plan


def dhcv_attach_to_existing(plan, graph, available, pch_ranks, depth_limit,
                            eligible_parents=None, cnn_chains=None):
    """Repair to existing CHs in PCH order, then try CNN1's CH (Exception 1)."""
    pending = set(available)
    safe = set(plan) if eligible_parents is None else set(eligible_parents)
    paths = cnn_chains or {}
    D = int(depth_limit)
    if not pending:
        return plan, pending

    # All PCH options are attempted in order, *not* just CNN1.
    for _ in range(D + 1):
        progress = False
        for i in sorted(tuple(pending)):
            chain = paths.get(i, (i,))
            for root in pch_ranks.get(i, ()):
                if root not in chain or root not in plan or plan[root] != (root, None, 0):
                    continue
                seq = chain[:chain.index(root) + 1]
                if any(v not in graph.get(u, ()) for u, v in zip(seq, seq[1:])):
                    continue
                proposed = {}
                feasible = True
                for k in range(len(seq) - 2, -1, -1):
                    node, parent = seq[k], seq[k + 1]
                    if parent not in safe and parent not in proposed:
                        feasible = False
                        break
                    ps = proposed.get(parent, plan.get(parent))
                    if ps is None or ps[0] != root or ps[2] + 1 > D:
                        feasible = False
                        break
                    if node in plan:
                        if plan[node][0] != root:
                            feasible = False
                            break
                    elif node in pending:
                        proposed[node] = (root, parent, ps[2] + 1)
                    else:
                        feasible = False
                        break
                if feasible and i in proposed:
                    plan.update(proposed)
                    pending.difference_update(proposed)
                    safe.update(proposed)
                    progress = True
                    break
            if i not in pending:
                continue
            # Last fallback, CNN1's CH.
            if len(chain) > 1:
                j = chain[1]
                if j in safe and j in plan and j in graph.get(i, ()):
                    root, _, dep = plan[j]
                    if dep + 1 <= D:
                        plan[i] = (root, j, dep + 1)
                        pending.discard(i)
                        safe.add(i)
                        progress = True
        if not progress:
            break
    return plan, pending


def dhcv_validate_forest(plan, physical, D, allow_grace=()):
    """Strong connected-tree invariants for every non-grace assignment."""
    grace = set(allow_grace)
    for node, (root, parent, depth) in plan.items():
        if depth > D or depth < 0:
            raise AssertionError('DHCV hop limit violated: ' + str(node))
        if parent is None:
            if node != root or depth != 0:
                raise AssertionError('Non-root DHCV singleton: ' + str(node))
            continue
        if node not in grace and parent not in physical.get(node, ()):
            raise AssertionError('DHCV nonphysical parent link: ' + str(node))
        if parent not in plan:
            raise AssertionError('DHCV missing parent: ' + str(node))
        proot, _, pd = plan[parent]
        if proot != root or pd + 1 != depth:
            raise AssertionError(
                'DHCV inconsistent root/ancestor: node=' + str(node) +
                ' assignment=' + repr((root, parent, depth)) +
                ' parent_assignment=' + repr(plan[parent]))
    return True


def dhcv_commit_forest(cluster, plan, config, *, event_reason='dhcv_renew', grace=()):
    """Atomic role, root, parent and zone-index commit on EXISTING vehicle records.

    Critically this does not replace DataTable, HashTable, SUMO update, or the
    shared root-based stability metric. All membership sets are reconstructed
    from the authoritative parent pointers. A renewed CM of the same root
    remains in the same residence episode, even if its relay parent changes.
    """
    grace = set(grace)
    ids = cluster.veh_table.ids()
    children = {i: set() for i in ids}
    for i, (root, parent, depth) in plan.items():
        if parent is not None:
            children[parent].add(i)
    root_direct = {i: set() for i in ids}
    root_indirect = {i: set() for i in ids}
    for i, (root, parent, depth) in plan.items():
        if parent is None:
            continue
        if depth == 1:
            root_direct[root].add(i)
        else:
            root_indirect[root].add(i)
    previous = {i: cluster._tvct_state(i) for i in ids}
    count_ch_to_cm = 0
    for i in sorted(ids):
        st = cluster.veh_table.values(i)
        old_role, old_root = previous[i]
        new = plan.get(i)
        role = ('SA' if new is None else 'CH' if new[1] is None else 'MEM')
        root = None if new is None else new[0]
        parent = None if new is None else new[1]
        depth = None if new is None else new[2]
        if old_role == 'CH' and role == 'MEM':
            count_ch_to_cm += 1

        # Preserve the existing linked-list episode *format* used elsewhere in
        # the project, not just the newer stability_episodes metric.
        record = st.get('cluster_record')
        if record is not None and getattr(record, 'tail', None) is not None:
            current_tail = record.tail
            value = current_tail.value
            same_cm = (role == 'MEM' and old_role == 'MEM' and
                       old_root == root and current_tail.key == root and
                       value.get('is_ch') is False and value.get('timer') is not None)
            if same_cm:
                if value.get('start_time') is not None and (
                        value['start_time'] + value['timer'] - 1 < cluster.time):
                    value['timer'] += 1
                parent_list = value.setdefault('secondary_ch', [])
                relay = None if parent == root else parent
                if not parent_list or parent_list[-1] != relay:
                    parent_list.append(relay)
            elif role == 'MEM' and (old_role != role or old_root != root):
                new_value = {'is_ch': False, 'secondary_ch': [None if parent == root else parent],
                             'start_time': cluster.time, 'ef': None, 'timer': 1,
                             'interrupt': []}
                if current_tail.key is None and value.get('timer') is None and (
                        value.get('start_time') is None and not value.get('is_ch')):
                    current_tail.key = root
                    current_tail.value = new_value
                else:
                    record.append(root, new_value)
            elif role == 'CH' and old_role != 'CH':
                if (current_tail.key is None and value.get('timer') is None and
                        value.get('start_time') is None and not value.get('is_ch')):
                    value['is_ch'] = True
                else:
                    record.append(None, {'is_ch': True, 'secondary_ch': [],
                                         'start_time': None, 'ef': None,
                                         'timer': None, 'interrupt': []})
            elif role == 'SA' and old_role != 'SA':
                record.append(None, {'is_ch': False, 'secondary_ch': [],
                                     'start_time': None, 'ef': None,
                                     'timer': None, 'interrupt': []})

        st['cluster_head'] = role == 'CH'
        st['primary_ch'] = root if role == 'MEM' else None
        st['secondary_ch'] = parent if role == 'MEM' and parent != root else None
        st['root_ch'] = root
        st['parent_node'] = parent
        st['parent_id'] = parent
        st['hop_count'] = depth
        st['role'] = ('CH' if role == 'CH' else
                      ('RN' if children[i] else 'CM') if role == 'MEM' else 'SA')
        st['root_connection_valid'] = role == 'CH' or (role == 'MEM' and i not in grace)
        st['direct_children'] = children[i]
        st['cluster_members'] = root_direct[i] if role == 'CH' else set()
        st['sub_cluster_members'] = (root_indirect[i] if role == 'CH'
                                     else set(children[i]))
        st['gates'] = {}
        st['gate_chs'] = set()
        st['path_bottleneck'] = None if role != 'CH' else 0.0
        st['committed_link_score'] = None
        st['current_root_cost'] = None
        st['current_parent_cost'] = None
        if role == 'CH' and old_role != 'CH':
            st['start_ch_zone'] = st['macro_zone']
        elif role != 'CH':
            st['start_ch_zone'] = None
        if role == 'MEM' and root != old_root:
            st['priority_ch'] = root
            st['priority_counter'] = getattr(config, 'priority_counter', 0)
        elif role == 'CH':
            st['priority_ch'] = None
        if role != old_role or root != old_root:
            st['counter'] = getattr(config, 'counter', 0)

    cluster.dhcv_ch_to_cm_changes = getattr(cluster, 'dhcv_ch_to_cm_changes', 0) + count_ch_to_cm
    cluster.all_chs = {i for i,(r,p,d) in plan.items() if p is None} | cluster.bus_table.ids()
    cluster.stand_alone = ids - set(plan)
    for zone in cluster.zone_ch:
        cluster.zone_ch[zone].clear()
        cluster.zone_stand_alone[zone].clear()
    for i in ids:
        st = cluster.veh_table.values(i)
        z = st['macro_zone']
        if st['cluster_head']:
            cluster.zone_ch[z].add(i)
        elif i in cluster.stand_alone:
            cluster.zone_stand_alone[z].add(i)
    for i in cluster.bus_table.ids():
        cluster.zone_ch[cluster.bus_table.values(i)['macro_zone']].add(i)
    cluster._mmzca_log_tvct_transitions(previous, event_reason)


# ---------------------------------------------------------------------------
# VMaSC state machine: Section III / Algorithm 1, IEEE TVT 65(4), 2016.
# ---------------------------------------------------------------------------
from collections import deque as _vmasc_deque
import math as _vmasc_math


class VMaSCProtocol:
    """Clustering-only VMaSC, with real CH/CM/SE/IN/ISO-CH states.

    The original 802.11p MAC/PHY and HELLO/JOIN packet successes are *not*
    simulated here. With a one-second SUMO trace, beacon information is
    delivered reliably at a tick boundary; JOIN_REQ/JOIN_RESP are accepted
    immediately if hop and capacity constraints are satisfied. The published
    state machine, timer durations, preference ordering, and merge feasibility
    are retained. See README for what cannot be faithfully recovered from FCD.
    """

    def __init__(self, table, config):
        self.table = table
        self.config = config
        self.graph = {}
        self.scores = {}
        self.epoch_serial = {}
        self.contacts = {}
        self.merges = 0
        self.joins = 0
        self.ch_elections = 0
        self.se_retries = 0
        self._validate_config()

    def _validate_config(self):
        c = self.config
        if int(c.vmasc_hops) < 1:
            raise ValueError('VMaSC MAX_HOP must be >=1')
        if int(c.vmasc_max_member_ch) < 1 or int(c.vmasc_max_member_cm) < 1:
            raise ValueError('VMaSC CH/CM direct child capacities must be positive')
        for k in ('vmasc_in_timer','vmasc_se_timer','vmasc_ch_timer',
                  'vmasc_cm_timer','vmasc_iso_ch_timer','vmasc_merge_timer'):
            if float(getattr(c,k)) <= 0:
                raise ValueError(k + ' must be positive')
        if not 0 < float(c.vmasc_direction_tolerance_deg) < 180:
            raise ValueError('vmasc_direction_tolerance_deg must be in (0,180)')

    def _st(self, vid):
        return self.table.veh_table.values(vid)

    @staticmethod
    def _reset_member(st):
        st.update(cluster_head=False, primary_ch=None, secondary_ch=None,
                  root_ch=None, parent_id=None, parent_node=None, hop_count=None,
                  role='SA', root_connection_valid=False, direct_children=set(),
                  cluster_members=set(), sub_cluster_members=set(),
                  current_root_cost=None, current_parent_cost=None,
                  committed_link_score=None)
        st['kernel_root_incarnation'] = None

    def _transition(self, vid, state, now):
        st = self._st(vid)
        old = st.get('vmasc_state')
        if old == state:
            return
        st['vmasc_state'] = state
        st['vmasc_since'] = float(now)
        st['vmasc_attempt_after'] = float(now)
        st['vmasc_link_lost_since'] = None
        st['vmasc_empty_since'] = None
        if state == 'ISO_CH':
            # SE_BACK requires a NEWLY DISCOVERED CH/CM; a previously
            # known, capacity-full CH is not a fresh discovery every tick.
            # VIB covers up to MAX_HOP, not just one-hop adjacency.
            st['vmasc_seen_vib'] = (set(self._multi_hop(vid, int(self.config.vmasc_hops)))
                                    - {vid}) if self.graph else set()
        if state in ('IN','SE'):
            self._reset_member(st)
        elif state in ('CH','ISO_CH'):
            # CH and isolated CH have identical root roles for metrics.
            # An ISO_CH -> CH transition is not a new CH incarnation.
            continuing = old in ('CH','ISO_CH') and st.get('cluster_head') is True
            st['cluster_head'] = True
            st['root_ch'] = vid
            st['primary_ch'] = None
            st['secondary_ch'] = None
            st['parent_id'] = None
            st['parent_node'] = None
            st['hop_count'] = 0
            st['role'] = 'CH'
            st['root_connection_valid'] = True
            if not continuing:
                serial = self.epoch_serial.get(vid, 0) + 1
                self.epoch_serial[vid] = serial
                st['kernel_root_incarnation'] = serial
                st['direct_children'] = set()
                st['cluster_members'] = set()
                st['sub_cluster_members'] = set()
            if state == 'CH' and old not in ('CH','ISO_CH'):
                self.ch_elections += 1

    def _new_nodes(self, active, now):
        for i in active:
            st = self._st(i)
            if st.get('vmasc_state') is None:
                self._transition(i, 'IN', now)

    def _multi_hop(self, source, depth):
        seen = {source: 0}
        queue = _vmasc_deque([source])
        while queue:
            node = queue.popleft()
            if seen[node] >= depth:
                continue
            for j in sorted(self.graph.get(node, ())):
                if j not in seen:
                    seen[j] = seen[node] + 1
                    queue.append(j)
        return seen

    def _compute_scores(self, active):
        """The paper's AVGREL_SPEED_i, Eq. (1), over MAX_HOP same-direction peers."""
        depth = int(self.config.vmasc_hops)
        for i in active:
            reach = self._multi_hop(i, depth)
            reach.pop(i, None)
            v = float(self._st(i)['speed'])
            self.scores[i] = (sum(abs(v - float(self._st(j)['speed'])) for j in reach) / len(reach)
                              if reach else 0.0)
            self._st(i)['vmasc_avg_rel_speed'] = self.scores[i]
            self._st(i)['vmasc_vib'] = reach

    def _children(self, active):
        children = {i: set() for i in active}
        for i in active:
            st = self._st(i)
            if st.get('vmasc_state') != 'CM':
                continue
            p = st.get('parent_node')
            if p in children:
                children[p].add(i)
        return children

    def _root_valid(self, vid, active):
        st = self._st(vid)
        if st.get('vmasc_state') in ('CH','ISO_CH'):
            return True
        if st.get('vmasc_state') != 'CM':
            return False
        root = st.get('root_ch')
        if root not in active or self._st(root).get('vmasc_state') not in ('CH','ISO_CH'):
            return False
        node = vid
        seen = set()
        for expected in range(int(st.get('hop_count') or -1), 0, -1):
            if node in seen:
                return False
            seen.add(node)
            s = self._st(node)
            parent = s.get('parent_node')
            if parent not in active or parent not in self.graph.get(node, ()):
                return False
            if self._st(parent).get('hop_count') != expected - 1:
                return False
            if self._st(parent).get('root_ch') != root:
                return False
            node = parent
        return node == root

    def _to_se_branch(self, vid, now, active):
        # A lost parent invalidates every descendant, not just one leaf.
        children = self._children(active)
        queue = [vid]
        visited = set()
        while queue:
            i = queue.pop()
            if i in visited or i not in active:
                continue
            visited.add(i)
            queue.extend(children.get(i, ()))
            self._transition(i, 'SE', now)
        return visited

    def _attach(self, vid, parent, now, active, children):
        s = self._st(vid)
        ps = self._st(parent)
        if s['vmasc_state'] != 'SE' or parent not in self.graph.get(vid, ()):
            return False
        if ps.get('vmasc_state') not in ('CH','ISO_CH','CM'):
            return False
        if not ps.get('root_connection_valid', True):
            return False
        root = ps['root_ch']
        depth = int(ps['hop_count']) + 1
        if root not in active or depth > int(self.config.vmasc_hops):
            return False
        capacity = (int(self.config.vmasc_max_member_ch)
                    if ps['vmasc_state'] in ('CH','ISO_CH')
                    else int(self.config.vmasc_max_member_cm))
        if len(children.get(parent, ())) >= capacity:
            return False
        self._transition(vid, 'CM', now)
        s.update(cluster_head=False, root_ch=root, primary_ch=root,
                 parent_node=parent, parent_id=parent,
                 secondary_ch=parent if parent != root else None,
                 hop_count=depth, role='CM', root_connection_valid=True,
                 kernel_root_incarnation=self._st(root).get('kernel_root_incarnation'))
        children.setdefault(parent, set()).add(vid)
        self.joins += 1
        return True

    def _repair(self, active, now):
        # Physical VIB is known at the tick boundary. Lost-parent links are
        # verified for CM_TIMER seconds; retained-but-broken paths are flagged
        # invalid for stability/RCAP, and cannot accept descendants.
        members = sorted((i for i in active if self._st(i).get('vmasc_state') == 'CM'),
                         key=lambda i: (int(self._st(i).get('hop_count') or 0), i))
        for i in members:
            st = self._st(i)
            if st['vmasc_state'] != 'CM':
                continue
            p = st.get('parent_node')
            root = st.get('root_ch')
            # CM_TIMER measures missed HELLOs from the IMMEDIATE PARENT.
            # SUMO reveals departures instantly, but VMaSC does not: a
            # missing parent must first miss CM_TIMER worth of beacons.
            # Root-path validity is a separate, stricter metric/forwarding
            # flag; a downstream CM can keep hearing its parent while an
            # upstream connection is temporarily invalid.
            parent_advertising_cluster = (p in active and
                self._st(p).get('vmasc_state') in ('CH', 'ISO_CH', 'CM'))
            parent_hello = parent_advertising_cluster and p in self.graph.get(i, ())
            st['root_connection_valid'] = self._root_valid(i, active)
            if parent_hello:
                st['vmasc_link_lost_since'] = None
            else:
                lost_at = st.get('vmasc_link_lost_since')
                if lost_at is None:
                    st['vmasc_link_lost_since'] = float(now)
                elif now - float(lost_at) >= float(self.config.vmasc_cm_timer):
                    self._to_se_branch(i, now, active)

    def _expire_heads(self, active, now):
        children = self._children(active)
        for i in sorted(active):
            st = self._st(i)
            role = st.get('vmasc_state')
            if role == 'CH':
                if children.get(i):
                    st['vmasc_empty_since'] = None
                    continue
                if st.get('vmasc_empty_since') is None:
                    st['vmasc_empty_since'] = now
                elif now - st['vmasc_empty_since'] >= float(self.config.vmasc_ch_timer):
                    self._transition(i, 'SE', now)
            elif role == 'ISO_CH':
                if children.get(i):
                    if now - st['vmasc_since'] >= float(self.config.vmasc_iso_ch_timer):
                        self._transition(i, 'CH', now)
                else:
                    # Paper's SE_BACK: discovery of a CH/CM node that did NOT
                    # exist in the previous VIB. Merely seeing an old,
                    # capacity-full CH repeatedly must not cause SE/ISO churn.
                    vib_now = set(self._multi_hop(i, int(self.config.vmasc_hops))) - {i}
                    seen = set(st.get('vmasc_seen_vib', vib_now))
                    newly_discovered = vib_now - seen
                    st['vmasc_seen_vib'] = vib_now
                    if any(self._st(j)['vmasc_state'] in ('CH', 'CM')
                           for j in newly_discovered):
                        self._transition(i, 'SE', now)

    def _elect(self, active, now):
        # Each tick uses the available one-hop cluster advertisements. JOIN
        # succeeds if the parent has room; the original network's packet loss
        # and latency are not inferred from a mobility-only trace.
        children = self._children(active)
        for i in sorted(active):
            st = self._st(i)
            if st.get('vmasc_state') == 'IN':
                if now - st['vmasc_since'] >= float(self.config.vmasc_in_timer):
                    self._transition(i, 'SE', now)
        electors = sorted((i for i in active if self._st(i)['vmasc_state'] == 'SE'
                          and now >= self._st(i).get('vmasc_attempt_after', now)),
                          key=lambda i: (self.scores[i], i))
        for i in electors:
            st = self._st(i)
            if st['vmasc_state'] != 'SE':
                continue
            nbrs = self.graph.get(i, ())
            # Algorithm 1: CH advertisements first, then CM candidates, ordered
            # by average relative mobility; ISO-CH acts as a cluster head.
            heads = sorted((j for j in nbrs if self._st(j)['vmasc_state'] in ('CH','ISO_CH')),
                           key=lambda j: (self.scores[j], j))
            members = sorted((j for j in nbrs if self._st(j)['vmasc_state'] == 'CM'),
                             key=lambda j: (self.scores[j], j))
            if any(self._attach(i, j, now, active, children) for j in heads):
                continue
            if any(self._attach(i, j, now, active, children) for j in members):
                continue
            se_peers = {j for j in self._multi_hop(i, int(self.config.vmasc_hops))
                        if j != i and self._st(j)['vmasc_state'] == 'SE'}
            if not se_peers:
                self._transition(i, 'ISO_CH', now)
            elif all((self.scores[i], i) <= (self.scores[j], j) for j in se_peers):
                self._transition(i, 'CH', now)
            else:
                st['vmasc_attempt_after'] = now + float(self.config.vmasc_se_timer)
                self.se_retries += 1

    def _subtree(self, head, children):
        seen = set()
        todo = [(head, 0)]
        depths = {}
        while todo:
            i, d = todo.pop()
            if i in seen:
                raise RuntimeError('cycle in VMaSC membership tree')
            seen.add(i)
            depths[i] = d
            todo.extend((j, d+1) for j in children.get(i, ()))
        return depths

    def _merge(self, active, now):
        # Only direct CH-CH neighbors of the same direction; MERGE_TIMER is a
        # continuous physical-contact condition. Donor = higher AVGREL_SPEED.
        heads = {i for i in active if self._st(i)['vmasc_state'] == 'CH'}
        edges = {tuple(sorted((i,j))) for i in heads for j in self.graph.get(i, ()) if j in heads and i != j}
        self.contacts = {e: self.contacts.get(e, now) for e in edges}
        for edge in sorted(edges):
            a, b = edge
            if now - self.contacts[edge] < float(self.config.vmasc_merge_timer):
                continue
            if self._st(a)['vmasc_state'] != 'CH' or self._st(b)['vmasc_state'] != 'CH':
                continue
            winner, loser = sorted((a,b), key=lambda j: (self.scores[j], j))
            children = self._children(active)
            if len(children[winner]) >= int(self.config.vmasc_max_member_ch):
                continue
            # Donor CH must become a CM and preserve its descendants without
            # violating the *CM* child limit. Re-parenting arbitrary subtrees
            # would be an invented improvement and is therefore prohibited.
            if len(children[loser]) > int(self.config.vmasc_max_member_cm):
                continue
            branch = self._subtree(loser, children)
            if 1 + max(branch.values()) > int(self.config.vmasc_hops):
                continue
            # Do not merge a tree containing a CM in CM_TIMER link-loss grace.
            # An orphan or physically disconnected descendant cannot be
            # made root-connected simply by rewriting its root ID. The paper
            # requires connectivity of the merged cluster, so defer merging
            # until the old subtree is genuinely connected/repaired.
            if any(not self._root_valid(j, active)
                   for j in branch if j != loser):
                continue
            # A valid merge preserves same-direction membership of all nodes.
            angle = float(self._st(winner)['angle'])
            if any(abs((float(self._st(j)['angle'])-angle+180.0)%360.0-180.0) >
                   float(self.config.vmasc_direction_tolerance_deg) for j in branch):
                continue
            root_epoch = self._st(winner)['kernel_root_incarnation']
            for j, relative_depth in branch.items():
                st = self._st(j)
                st['root_ch'] = winner
                st['primary_ch'] = winner
                st['hop_count'] = 1 + relative_depth
                st['kernel_root_incarnation'] = root_epoch
                st['root_connection_valid'] = True
                if j == loser:
                    st['parent_node'] = winner
                    st['parent_id'] = winner
                    st['secondary_ch'] = None
                    st['cluster_head'] = False
                    st['role'] = 'CM'
                    st['vmasc_state'] = 'CM'
                    st['vmasc_since'] = now
                else:
                    p = st['parent_node']
                    st['secondary_ch'] = p if p != winner else None
            self.merges += 1
            # Reset contact once this pair stops being CH-CH; a later contact
            # between different CHs is a different merge event.
            self.contacts.pop(edge, None)

    def _commit_indexes(self, active):
        T = self.table
        children = self._children(active)
        T.all_chs.clear()
        T.stand_alone.clear()
        for zone in T.zone_ch:
            T.zone_ch[zone].clear()
            T.zone_stand_alone[zone].clear()
        for i in active:
            st = self._st(i)
            st['direct_children'] = set(children.get(i, ()))
            st['cluster_members'] = set(children.get(i, ()))
            st['sub_cluster_members'] = set()
            role = st['vmasc_state']
            if role in ('CH','ISO_CH'):
                T.all_chs.add(i)
                T.zone_ch[st['macro_zone']].add(i)
                st['cluster_head'] = True
                st['role'] = 'CH'
                st['root_connection_valid'] = True
            elif role in ('IN','SE'):
                T.stand_alone.add(i)
                T.zone_stand_alone[st['macro_zone']].add(i)
                st['cluster_head'] = False
                st['role'] = 'SA'
            else:
                st['cluster_head'] = False
                st['role'] = 'CM'
        for i in active:
            st = self._st(i)
            if st['vmasc_state'] == 'CM':
                root = st['root_ch']
                if root in active:
                    self._st(root)['sub_cluster_members'].add(i)

    def validate(self, active):
        c = self.config
        children = self._children(active)
        for i in active:
            st = self._st(i)
            state = st['vmasc_state']
            if state in ('CH','ISO_CH'):
                assert st['root_ch'] == i and st['hop_count'] == 0
                assert len(children[i]) <= int(c.vmasc_max_member_ch), ('CH capacity', i)
            elif state == 'CM':
                assert i not in children[i]
                assert len(children[i]) <= int(c.vmasc_max_member_cm), ('CM capacity', i)
                # During CM_TIMER a CM keeps its membership even if the
                # parent departed. Such a CM must be marked invalid and
                # cannot accept new children, but it must not fail validation.
                assert 1 <= int(st['hop_count']) <= int(c.vmasc_hops)
                if st.get('root_connection_valid'):
                    assert st['parent_node'] in active
                    assert st['root_ch'] in active
                    assert st['kernel_root_incarnation'] == self._st(st['root_ch'])['kernel_root_incarnation']
                    assert self._root_valid(i, active), ('false valid CM path', i)
                else:
                    assert st.get('vmasc_link_lost_since') is not None or (
                        st['parent_node'] in active and
                        self._st(st['parent_node']).get('vmasc_state') == 'CM'), (
                        'invalid CM without a missing-HELLO timer or upstream-invalid CM', i)
            else:
                assert st['root_ch'] is None and not st['cluster_head']

    def step(self, now):
        import utils.util as util
        active = {i for i in self.table.veh_table.ids()
                  if self._st(i).get('in_area', False)}
        if self.table.bus_table.ids():
            raise ValueError('VMaSC clustering-only baseline requires bus-free traces')
        self._new_nodes(active, now)
        self.graph = util.vmasc_neighbor_graph(
            self.table.veh_table, active, self.config.veh_trans_range,
            self.config.vmasc_direction_tolerance_deg)
        self._compute_scores(active)
        self._repair(active, now)
        self._expire_heads(active, now)
        self._elect(active, now)
        self._merge(active, now)
        # _repair() checks connectivity before CH state transitions and merges.
        # Recompute after ALL topology operations so no stale 'True' survives
        # if a root or a parent relationship changed later in this tick.
        # This is a validity check, not a re-clustering operation.
        for i in active:
            st = self._st(i)
            if st.get('vmasc_state') == 'CM':
                st['root_connection_valid'] = self._root_valid(i, active)
        self._commit_indexes(active)
        if bool(getattr(self.config,'vmasc_validate',True)):
            self.validate(active)
        return active
