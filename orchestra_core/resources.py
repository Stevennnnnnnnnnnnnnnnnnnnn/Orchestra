"""Conservative host/GPU capacity and bounded model placement plans."""
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import shutil
import time

GIB=1024**3


def snapshot(path='.'):
    data={'cpu_threads':os.cpu_count() or 1,'disk_free_bytes':shutil.disk_usage(path).free,
          'ram_total_bytes':None,'ram_available_bytes':None,'gpu':[]}
    if os.name=='nt':
        import ctypes, winreg
        class Status(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        m=Status(); m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            data.update(ram_total_bytes=m.total,ram_available_bytes=m.available,ram_load_percent=m.load)
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'SYSTEM\CurrentControlSet\Control\Video') as key:
                for i in range(winreg.QueryInfoKey(key)[0]):
                    try:
                        with winreg.OpenKey(key,winreg.EnumKey(key,i)+r'\0000') as adapter:
                            name=winreg.QueryValueEx(adapter,'DriverDesc')[0]
                            size=winreg.QueryValueEx(adapter,'HardwareInformation.qwMemorySize')[0]
                            if isinstance(size,bytes): size=int.from_bytes(size,'little')
                            entry={'name':name,'total_bytes':int(size),'free_bytes':None,'source':'driver registry'}
                            if entry not in data['gpu']: data['gpu'].append(entry)
                    except OSError: continue
        except OSError: pass
    else:
        try:
            rows=Path('/proc/meminfo').read_text().splitlines()
            values={r.split(':')[0]:int(r.split()[1])*1024 for r in rows if len(r.split())>=2 and r.split()[1].isdigit()}
            data.update(ram_total_bytes=values.get('MemTotal'),ram_available_bytes=values.get('MemAvailable'))
        except OSError: pass
        for card in Path('/sys/class/drm').glob('card[0-9]*'):
            try:
                total=int((card/'device/mem_info_vram_total').read_text()); used=int((card/'device/mem_info_vram_used').read_text())
                data['gpu'].append({'name':card.name,'total_bytes':total,'free_bytes':max(0,total-used),'source':'amdgpu sysfs'})
            except (OSError,ValueError): continue
    return data


def cpu_times():
    if os.name=='nt':
        import ctypes
        values=[ctypes.c_ulonglong() for _ in range(3)]
        if ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(v) for v in values)):
            idle,kernel,user=(v.value for v in values)
            return idle,kernel+user
    else:
        try:
            v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
            return v[3]+v[4],sum(v)
        except (OSError,ValueError,IndexError): pass
    return None


def cpu_percent(before,after):
    if not before or not after or after[1]<=before[1]: return None
    return max(0,min(100,100*(1-(after[0]-before[0])/(after[1]-before[1]))))


@dataclass(frozen=True)
class Limits:
    seconds:int=300
    model_calls:int=12
    input_chars:int=100000
    output_tokens:int=4096
    context:int=4096
    cpu_workers:int=2
    ram_reserve:int=4*GIB
    vram_reserve:int=2*GIB
    disk_reserve:int=512*1024**2
    residency_seconds:int=120
    allow_cpu_offload:bool=False
    population:int=24
    generations:int=24
    recursion:int=2

    def __post_init__(self):
        vals=asdict(self)
        for name,value in vals.items():
            if name=='allow_cpu_offload':
                if type(value) is not bool: raise ValueError(name)
            elif type(value) is not int or value<0: raise ValueError(name)
        if not 5<=self.seconds<=86400 or not 1<=self.cpu_workers<=min(12,os.cpu_count() or 1): raise ValueError('runtime/worker limits')
        if not 512<=self.context<=32768 or not 1<=self.population<=128 or not 0<=self.generations<=1000 or self.recursion>8: raise ValueError('search/context limits')
        if self.residency_seconds>3600 or self.model_calls>2000 or self.output_tokens>1000000: raise ValueError('inference limits')


def placement(model, host, loaded, limits, needed_context, purpose='completion'):
    """Estimates are admission controls, not measured allocator requirements."""
    if purpose not in ('completion','embedding'): raise ValueError('Invalid model purpose')
    if purpose not in model.capabilities or model.weight_bytes<=0: return {'eligible':False,'reason':'not a local '+purpose+' model'}
    if needed_context>limits.context or (model.context and needed_context>model.context): return {'eligible':False,'reason':'context capacity'}
    resident=next((m for m in loaded if m.get('name',m.get('model'))==model.name),None)
    context=min(limits.context,model.context or limits.context,max(1024,1<<(max(1,needed_context)-1).bit_length()))
    if resident:
        resident_context=int(resident.get('context_length',0) or 0)
        if context<=resident_context<=min(limits.context,model.context or limits.context): context=resident_context
    # Conservative fp16 KV estimate from model metadata when available, otherwise reserve a broad bound.
    kv_per_token=model.kv_per_token or 256*1024
    kv=kv_per_token*context
    workspace=max(512*1024**2,model.weight_bytes//10)
    total=model.weight_bytes+kv+workspace
    resident_bytes=int(resident.get('size',0)) if resident else 0
    current_vram=int(resident.get('size_vram',0)) if resident else 0
    gpu_cap=max((g.get('free_bytes') if g.get('free_bytes') is not None else g.get('total_bytes',0)-sum(int(m.get('size_vram',0)) for m in loaded) for g in host.get('gpu',[])),default=0)
    gpu_cap=max(0,gpu_cap+current_vram-limits.vram_reserve)
    ram=host.get('ram_available_bytes')
    if ram is None: return {'eligible':False,'reason':'RAM availability unknown'}
    ram_cap=max(0,ram+max(0,resident_bytes-current_vram)-limits.ram_reserve)
    gpu_needed=min(total,gpu_cap)
    ram_needed=max(512*1024**2,total-gpu_needed)+min(model.weight_bytes//4,2*GIB)
    if total>gpu_cap and not limits.allow_cpu_offload: return {'eligible':False,'reason':'GPU headroom; CPU offload disabled','estimated_bytes':total,'gpu_budget':gpu_cap}
    if ram_needed>ram_cap: return {'eligible':False,'reason':'RAM headroom','estimated_host_bytes':ram_needed}
    return {'eligible':True,'context':context,'estimated_weight_bytes':model.weight_bytes,'estimated_kv_bytes':kv,
            'estimated_workspace_bytes':workspace,'estimated_host_bytes':ram_needed,'estimated_gpu_bytes':gpu_needed,
            'placement_estimate':'gpu' if total<=gpu_cap else 'hybrid' if gpu_cap else 'cpu','resident':bool(resident),
            'gpu_budget':gpu_cap,'ram_budget':ram_cap}
