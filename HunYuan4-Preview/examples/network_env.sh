#!/usr/bin/env bash
# Source this file with the peer's IP; no interface name is hardcoded.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Source this file with the peer IP.' >&2
  exit 2
fi
read -r MY_IP NIC < <(python3 -I -S -B - "${1:?Missing peer IP}" <<'PY'
import fcntl,ipaddress,os,re,socket,struct,sys
peer=str(ipaddress.IPv4Address(sys.argv[1]))
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
    # UDP connect performs route selection; no packet is sent.
    probe.connect((peer,9))
    ip=os.environ.get('HY4_LOCAL_IP_OVERRIDE') or probe.getsockname()[0]
    matches=[]
    for index,name in socket.if_nameindex():
        try:
            raw=fcntl.ioctl(probe.fileno(),0x8915,struct.pack('256s',name.encode()[:15]))
            address=socket.inet_ntoa(raw[20:24])
            if address==ip:matches.append(name)
        except OSError:pass
    nic=os.environ.get('HY4_NIC_OVERRIDE')
    if nic:assert nic in matches, 'Override interface does not own selected source IP'
    else:
        assert len(matches)==1, 'Source IP does not map to exactly one primary IPv4 interface'
        nic=matches[0]
    flags=struct.unpack('H',fcntl.ioctl(probe.fileno(),0x8913,struct.pack('256s',nic.encode()[:15]))[16:18])[0]
    assert flags&1, 'Selected interface is down'
assert nic and re.fullmatch(r'[A-Za-z0-9_.:-]+',nic), 'Invalid route interface'
assert not nic.startswith(('lo','docker','veth','br-')), 'Peer route selected a virtual/local interface'
print(str(ipaddress.IPv4Address(ip)),nic)
PY
)
export MY_IP NIC
export HCCL_IF_IP="$MY_IP"
export GLOO_SOCKET_IFNAME="$NIC" HCCL_SOCKET_IFNAME="$NIC" IP_SOCKET_IFNAME="$NIC"
