"""Writes test/fixtures/* and test/expected.json. Run: .venv/bin/python test/make_fixtures.py
Everything here is only ever *written* with pickle.dumps; the parser under test never executes it."""
import collections, datetime, decimal, json, os, pickle, random, struct
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, 'fixtures')
os.makedirs(FIX, exist_ok=True)
for f in os.listdir(FIX):
    os.remove(os.path.join(FIX, f))


def put(name, data):
    assert len(data) < 1_000_000, name
    with open(os.path.join(FIX, name), 'wb') as fh:
        fh.write(data)


def fhex(x):
    return struct.pack('>d', x).hex()


def enc(x):
    """Canonical, JSON-able description of a Python value (the JS side builds the same from nodes)."""
    if x is None:
        return {'t': 'none'}
    if isinstance(x, bool):
        return {'t': 'bool', 'v': x}
    if isinstance(x, int):
        return {'t': 'int', 'v': str(x)}
    if isinstance(x, float):
        return {'t': 'float', 'v': fhex(x)}
    if isinstance(x, str):
        return {'t': 'str', 'v': x}
    if isinstance(x, bytearray):
        return {'t': 'bytearray', 'hex': bytes(x).hex()}
    if isinstance(x, bytes):
        return {'t': 'bytes', 'hex': x.hex()}
    if isinstance(x, list):
        return {'t': 'list', 'v': [enc(i) for i in x]}
    if isinstance(x, tuple):
        return {'t': 'tuple', 'v': [enc(i) for i in x]}
    if isinstance(x, frozenset):
        return {'t': 'frozenset', 'v': [enc(i) for i in x]}
    if isinstance(x, set):
        return {'t': 'set', 'v': [enc(i) for i in x]}
    if isinstance(x, collections.OrderedDict):
        return {'t': 'odict', 'v': [[enc(k), enc(v)] for k, v in x.items()]}
    if isinstance(x, dict):
        return {'t': 'dict', 'v': [[enc(k), enc(v)] for k, v in x.items()]}
    if isinstance(x, datetime.datetime):
        return {'t': 'datetime', 'v': x.isoformat()}
    if isinstance(x, decimal.Decimal):
        return {'t': 'decimal', 'v': str(x)}
    raise TypeError(type(x))


basic = {
    'nested': {'a': [1, 2, (3, 4)], 'b': {'c': None, 'd': (True, False)}, 'e': [[], {}, ()]},
    'set': {1, 2, 3},
    'frozenset': frozenset(['a', 'b']),
    'none': None, 'true': True, 'false': False,
    'ints': [0, -1, 255, 256, 65535, 65536, 2**31 - 1, -2**31, 2**32, 2**63 + 5, -(2**100)],
    'floats': [0.0, -0.0, 0.1, 1.5e300, float('nan'), float('inf'), float('-inf')],
    'str': 'héllo wörld ✓ 日本語 \U0001f600 back\\slash\nnewline',
    'empty_str': '',
    'bytes': b'\x00\x01abc\xff',
    'bytearray': bytearray(b'xyz\x00'),
    'odict': collections.OrderedDict([('x', 1), ('y', [2])]),
    'dt': datetime.datetime(2024, 3, 5, 6, 7, 8, 9),
    'dec': decimal.Decimal('1.2345'),
}
expected = {'basic': enc(basic), 'protocols': {}}

for p in range(6):
    put(f'basic_p{p}.pkl', pickle.dumps(basic, protocol=p))
    shared = [1, 2]
    selfref = []
    selfref.append(selfref)
    selfref.append('end')
    put(f'refs_p{p}.pkl', pickle.dumps({'pair': [shared, shared], 'selfref': selfref}, protocol=p))
expected['refs'] = {'selfref_len': 2}

big = bytes(range(256)) * 800  # 204800 bytes
for p in range(3, 6):
    put(f'bigbytes_p{p}.pkl', pickle.dumps({'head': 'x', 'big': big, 'tail': 7}, protocol=p))
expected['big'] = {'length': len(big), 'head_hex': big[:64].hex()}

# ---- numpy
arrs = {
    'f8': np.arange(6, dtype='<f8').reshape(2, 3) + 0.5,
    'i4F': np.asfortranarray(np.arange(12, dtype='<i4').reshape(3, 4) - 5),
    'b': np.array([True, False, True, True]),
    'U5': np.array(['ab', 'cdefg', 'éè'], dtype='<U5'),
    'O': np.array(['x', None, 3, (1, 2)], dtype=object),
    'be': np.arange(3, dtype='>i2'),
}
scalar = np.float64(2.5)
for p in range(6):
    obj = dict(arrs)
    obj['scalar'] = scalar
    put(f'numpy_p{p}.pkl', pickle.dumps(obj, protocol=p))
nexp = {}
for k, a in arrs.items():
    e = {'shape': list(a.shape), 'descr': a.dtype.str, 'fortran': bool(a.flags.f_contiguous and not a.flags.c_contiguous)}
    if a.dtype == object:
        e['items'] = [enc(i) for i in a.ravel()]
    else:
        e['raw_hex'] = a.tobytes('A').hex()
    nexp[k] = e
nexp['scalar'] = {'descr': scalar.dtype.str, 'raw_hex': scalar.tobytes().hex()}
expected['numpy'] = nexp

# ---- pandas
df1 = pd.DataFrame({'a': [1, 2, 3], 'b': [1.5, 2.5, 3.5], 'c': ['x', 'y', 'z']})
df2 = pd.DataFrame({'v': [10, 20, 30], 'w': [0.25, 0.5, 0.75]}, index=['r1', 'r2', 'r3'])
s1 = pd.Series([1.5, 2.5, 3.5, 4.5], name='vals')
for p in (2, 4, 5):
    put(f'df_range_p{p}.pkl', pickle.dumps(df1, protocol=p))
    put(f'df_strindex_p{p}.pkl', pickle.dumps(df2, protocol=p))
    put(f'series_p{p}.pkl', pickle.dumps(s1, protocol=p))


def block_exp(df):
    out = []
    for b in df._mgr.blocks:
        v = b.values
        out.append({'locs': [int(i) for i in b.mgr_locs.as_array], 'shape': list(v.shape), 'descr': v.dtype.str,
                    'values': [i.item() if hasattr(i, 'item') else i for i in v.ravel('K')]})
    return out


expected['pandas'] = {
    'df_range': {'columns': list(df1.columns), 'index': {'start': 0, 'stop': 3, 'step': 1}, 'blocks': block_exp(df1)},
    'df_strindex': {'columns': list(df2.columns), 'index_values': list(df2.index), 'blocks': block_exp(df2)},
    'series': {'name': 'vals', 'index': {'start': 0, 'stop': 4, 'step': 1}, 'shape': [4], 'descr': '<f8',
               'values': s1.tolist()},
}

# ---- frames and arrays for the viewer's table tests (values the host must reproduce)
frames = {}


def frame_exp(df):
    return {'columns': [str(c) for c in df.columns], 'index': [str(i) for i in df.index],
            'rows': [[(x.item() if hasattr(x, 'item') else x) for x in row] for row in df.to_numpy(dtype=object)]}


df_float = pd.DataFrame(np.arange(12, dtype='<f8').reshape(4, 3) * 0.5, columns=['x', 'y', 'z'], index=[10, 20, 30, 40])
df_mixed = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6], 'c': [0.5, 1.5, 2.5], 'd': [9.0, 8.0, 7.0], 'e': ['p', 'q', 'r'], 'f': ['s', 't', 'u']})
df_str = pd.DataFrame({'s1': ['aa', 'bb', 'cc'], 's2': ['dd', 'ee', 'ff']})
for p in (4,):
    put(f'df_float_p{p}.pkl', pickle.dumps(df_float, protocol=p))
    put(f'df_mixed_p{p}.pkl', pickle.dumps(df_mixed, protocol=p))
    put(f'df_str_p{p}.pkl', pickle.dumps(df_str, protocol=p))
for name, df in (('df_float', df_float), ('df_mixed', df_mixed), ('df_str', df_str), ('df_range', df1), ('df_strindex', df2)):
    frames[name] = frame_exp(df)
frames['series'] = {'rows': [[v] for v in s1.tolist()]}
obj2d = np.array([['a', 'b', 'c'], ['d', None, 'f']], dtype=object)
put('obj2d_p4.pkl', pickle.dumps({'grid': obj2d, 'w': np.arange(4, dtype='<f4')}, protocol=4))
frames['obj2d'] = {'rows': [['a', 'b', 'c'], ['d', 'None', 'f']]}
expected['frames'] = frames

# ---- protocol 5 out-of-band buffers
bufs = []
oob = [np.arange(6, dtype='<f8').reshape(2, 3), pickle.PickleBuffer(bytearray(b'0123456789')), pickle.PickleBuffer(b'ro')]
put('oob_p5.pkl', pickle.dumps(oob, protocol=5, buffer_callback=bufs.append))
expected['oob'] = {'buffers': len(bufs), 'readonly': [False, False, True]}

# ---- concatenated
put('concat.pkl', pickle.dumps({'first': [1, 2, 3]}, protocol=4) + pickle.dumps('second', protocol=2))

# ---- malicious (only ever dumped)
import os as _os


class Evil:
    def __reduce__(self):
        return (_os.system, ('echo pwned',))


put('evil_p2.pkl', pickle.dumps(Evil(), protocol=2))
put('evil_p0.pkl', pickle.dumps([Evil(), 1], protocol=0))
put('evil_p4.pkl', pickle.dumps({'x': Evil()}, protocol=4))

# ---- broken
good = pickle.dumps(basic, protocol=4)
put('truncated.pkl', good[: len(good) * 6 // 10])
rnd = random.Random(1234)
put('garbage.pkl', b'\xfa' + bytes(rnd.randrange(256) for _ in range(3000)))
put('garbage2.pkl', bytes(rnd.choice(b'(0123456789.}]ahlqrst\n') for _ in range(5000)))

with open(os.path.join(HERE, 'expected.json'), 'w') as fh:
    json.dump(expected, fh, indent=1, sort_keys=False)
print('fixtures:', len(os.listdir(FIX)))
