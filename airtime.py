"""Illustrative single-domain 802.11p budget, 10 MHz and 6 Mbit/s.

No wireless channel is simulated. See README.md for assumptions.
Run without arguments for the reference cases or use --help.
"""
import argparse
from math import ceil


def tx_us(psdu_bytes):
    if psdu_bytes < 1:
        raise ValueError('PSDU size must be positive')
    return 40 + 8 * ceil((16 + 8 * psdu_bytes + 6) / 48)


def estimate(cms, frame_bytes, beacon_hz=1, extra_unicasts=0):
    """Use one upward and one downward unicast per CM in a one-second window."""
    if cms < 0 or beacon_hz <= 0 or extra_unicasts < 0:
        raise ValueError('Use nonnegative counts and a positive beacon frequency')
    beacons = (cms + 1) * beacon_hz
    unicasts = 2 * cms + extra_unicasts
    frames = beacons + unicasts
    data_us = frames * tx_us(frame_bytes)
    # Illustrative 14-byte ACK at 6 Mbit/s after SIFS for each successful
    # unicast. Broadcast beacons get no MAC ACK. No retransmissions here.
    ack_us = unicasts * (32 + tx_us(14))
    # Serialize an AC_BE AIFS and one mean initial backoff for every data
    # frame. Idle intervals may overlap in reality. This is neither channel
    # busy ratio nor an upper bound on actual access delay.
    access_us = frames * (110 + 13 * 15 / 2)
    return (frames, data_us/10000, (data_us+ack_us+access_us)/10000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cms', type=int, default=35)
    parser.add_argument('--bytes', type=int, nargs='+', default=[300,500],
                        help='Complete MAC frame sizes in bytes, including headers and FCS.')
    parser.add_argument('--beacon-hz', type=int, default=1)
    parser.add_argument('--extra-unicasts', type=int, default=0,
                        help='Additional unicast one-hop transmissions in one second.')
    args = parser.parse_args()
    print('CMs  PSDU(B)  frames/s  data PPDU airtime(%)  serial budget incl. ACK/access(%)')
    for size in args.bytes:
        frames, data, serial = estimate(args.cms, size, args.beacon_hz, args.extra_unicasts)
        print(f'{args.cms:3}  {size:7}  {frames:8}  {data:20.2f}  {serial:33.2f}')
