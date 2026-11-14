"""Bounded engineering instrumentation; no numerical or scientific definitions."""
from collections import OrderedDict
import time,os

class BoundedExactLRU(OrderedDict):
    def __init__(self,initial=(),capacity=4000):
        if int(capacity)<1:raise ValueError('Positive covariance cache capacity required')
        self.capacity=int(capacity);self.hits=0;self.misses=0;self.evictions=0
        super().__init__()
        for k,v in dict(initial).items():self[k]=v
    def __getitem__(self,key):
        value=super().__getitem__(key);self.move_to_end(key);self.hits+=1;return value
    def __setitem__(self,key,value):
        self.misses+=1;super().__setitem__(key,value);self.move_to_end(key)
        if len(self)>self.capacity:self.popitem(last=False);self.evictions+=1

def peak_rss_bytes():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.sys.platform=='darwin' else 1024)
    except ImportError:
        try:
            import psutil
            m=psutil.Process().memory_info();return getattr(m,'peak_wset',None)
        except ImportError:return None

class CubeRuntimeProfiler:
    """Inclusive timings are explicitly labeled; do not add nested categories."""
    def __init__(self):self.shard='UNSCOPED';self.rows={};self.started=time.perf_counter()
    def set_shard(self,shard):self.shard=shard;self.rows={};self.started=time.perf_counter()
    def timed(self,category,callback,*args,**kwargs):
        start=time.perf_counter()
        try:return callback(*args,**kwargs)
        finally:
            row=self.rows.setdefault(category,{'calls':0,'inclusive_wall_seconds':0.})
            row['calls']+=1;row['inclusive_wall_seconds']+=time.perf_counter()-start
    def instrument_engine(self,E,covariance_capacity=4000):
        E.cov_cache=BoundedExactLRU(E.cov_cache,capacity=covariance_capacity)
        for name in ('context','cov'):
            original=getattr(E,name)
            def wrapped(*args,_name=name,_original=original,**kwargs):return self.timed(_name,_original,*args,**kwargs)
            setattr(E,name,wrapped)
        return self
    def snapshot(self):
        return [{'shard':self.shard,'category':name,'peak_ram_bytes':peak_rss_bytes(),
                 'shard_wall_seconds':time.perf_counter()-self.started,'timing_semantics':'INCLUSIVE; nested categories must not be summed',**values}
                for name,values in sorted(self.rows.items())]
