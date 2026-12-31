"""Generate the small, version-specific expert index for the on-device converter."""
import gguf
import json
import struct
import sys
from pathlib import Path

def index(layout, offsets):
    data = bytearray(b'O55W4v01')
    assert len(layout['layers']) == 40
    for i, layer in enumerate(layout['layers']):
        group, = layer['groups']
        assert layer['layer'] == i and group['expert_count'] == 256 and group['expert_begin'] == 0
        items = group['tensors']
        assert [t['tensor_family'] for t in items] == ['ffn_'+k+'_exps' for k in ['gate','up','down']]
        assert [t['offset_in_expert'] for t in items] == [0,589824,1179648]
        assert [t['type'] for t in items[:2]] == ['Q4_K','Q4_K']
        stride = {'Q6_K':2039808,'Q4_K':1769472}[items[2]['type']]
        assert group['expert_stride'] == stride
        data.extend(struct.pack('<QQ', offsets[group['tensor_name']], stride))
    return data

if __name__ == '__main__':
    model = gguf.GGUFReader(sys.argv[1])
    meta = json.loads(model.fields['les.moe.layout'].contents())
    Path(sys.argv[2]).write_bytes(index(meta, {t.name:int(t.data_offset) for t in model.tensors}))
