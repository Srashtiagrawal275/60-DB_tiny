"""Selected inference tests, including the Python 3.10 pytest startup workaround."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.prefix)/'live_deps'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import pytest
torch.set_num_threads(2)
try:
    from _pytest.nodeid import NodeId
except ImportError:
    NodeId=None
if NodeId and not hasattr(NodeId(path=''),'_str_cache'):
    init=NodeId.__init__
    def initialize(self,**kwargs):
        init(self,**kwargs)
        object.__setattr__(self,'_str_cache',None)
    NodeId.__init__=initialize
sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_live_v5.py',
 'tests/test_v5_streaming_parity.py','tests/test_zipformer2.py','-k',
 'test_live_v5 or test_v5_streaming_parity or streaming_equals_offline or streaming_greedy_equals_offline_greedy or chunk_boundary_causality']))
