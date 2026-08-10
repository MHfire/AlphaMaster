import json, sys, glob
from pathlib import Path
sys.path.insert(0,'.')
from model_core.vocab import FORMULA_VOCAB
from utils.naming import parse_artifact_key
names = FORMULA_VOCAB.token_names

for f in sorted(glob.glob('strategies/best_*.json')):
    d = json.load(open(f))
    stem_sym, stem_tf = parse_artifact_key(Path(f).stem.replace('best_', '', 1))
    sym = d.get('symbol') or stem_sym or f
    tf  = d.get('timeframe') or stem_tf or '—'
    tok = d['formula']
    rd  = ' -> '.join(names[t] for t in tok)
    sc  = d.get('best_score', 'N/A')
    print(f"{sym} {tf}  score={sc:.3f}")
    print(f"  {rd}")
    print()
