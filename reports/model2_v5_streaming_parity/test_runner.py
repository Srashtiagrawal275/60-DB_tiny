import sys,pytest,torch
from _pytest.nodeid import NodeId
torch.set_num_threads(1)
# Python 3.10 slots workaround, confined to pytest in this process.
if not hasattr(NodeId(path=''),'_str_cache'):
 init=NodeId.__init__
 def initialize(self,**kwargs):
  init(self,**kwargs)
  object.__setattr__(self,'_str_cache',None)
 NodeId.__init__=initialize
sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_v5_streaming_parity.py','tests/test_zipformer2.py','-k','test_v5_streaming_parity or streaming_equals_offline or streaming_greedy_equals_offline_greedy or chunk_boundary_causality','--tb=short']))
