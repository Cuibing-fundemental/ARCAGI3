import collections
import ipaddress
import json
import re
import socket
import struct
import time

server='10.193.46.174'
client_port=48040
segments=[]
with socket.socket(socket.AF_PACKET,socket.SOCK_RAW,socket.htons(0x0800)) as capture:
    capture.bind(('eth0',0))
    capture.settimeout(0.5)
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        try: frame=capture.recv(65535)
        except socket.timeout: continue
        if len(frame)<54 or frame[12:14]!=b'\x08\x00': continue
        ip=frame[14:]
        if ip[9]!=6 or str(ipaddress.IPv4Address(ip[12:16]))!=server: continue
        ip_header=(ip[0]&15)*4
        tcp=ip[ip_header:]
        if len(tcp)<20: continue
        src,dst,seq=struct.unpack('!HHI',tcp[:8])
        if src!=80 or dst!=client_port: continue
        tcp_header=(tcp[12]>>4)*4
        total=struct.unpack('!H',ip[2:4])[0]
        payload=tcp[tcp_header:total-ip_header]
        if payload: segments.append((seq,payload))
stream=bytearray()
end=None
for seq,payload in sorted(segments):
    if end is not None:
        if seq+len(payload)<=end: continue
        if seq<end: payload=payload[end-seq:];seq=end
    stream.extend(payload)
    end=seq+len(payload)
counts=collections.Counter()
chars=collections.Counter()
for match in re.finditer(rb'(?m)^data:\s*(\{[^\r\n]*\})\s*\r?$',bytes(stream)):
    try: packet=json.loads(match.group(1))
    except (ValueError,UnicodeError): continue
    counts['json_sse_events']+=1
    for choice in packet.get('choices',[]):
        delta=choice.get('delta',{})
        if choice.get('finish_reason') is not None: counts['finish_events']+=1
        for key,value in delta.items():
            if value:
                counts['delta_'+key]+=1
                if isinstance(value,str): chars[key]+=len(value)
                elif key=='tool_calls':
                    for call in value:
                        chars['tool_argument_characters']+=len(call.get('function',{}).get('arguments',''))
print(json.dumps({'sample_seconds':10,'incoming_payload_bytes':len(stream),'payload_segments':len(segments),
                  'event_counts':dict(counts),'delta_character_counts':dict(chars)},ensure_ascii=True))
