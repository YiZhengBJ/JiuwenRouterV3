"""Step-level routing. Runtime dependencies: stdlib, frozen features and official API."""
import json
import math
from pathlib import Path
from tier_features import extract_features, STATE_FEATURES
from swerouter.router import RouterDecision

ROOT = Path(__file__).resolve().parent
MODEL = json.loads((ROOT/'model.json').read_text())
assert STATE_FEATURES == MODEL['features']
TIERS = tuple(MODEL['tiers'])
PRICES = MODEL['prices']

def vector(messages):
    f = extract_features({'messages':messages})
    return [float(f[k]) for k in STATE_FEATURES]

def predict(x, variant='full'):
    head = MODEL['local'] if variant=='local' else MODEL
    if variant=='clip':
        x = [min(h,max(l,v)) for v,l,h in zip(x,MODEL['minimum'],MODEL['maximum'])]
    z = [(v-m)/s for v,m,s in zip(x,head['mean'],head['scale'])]
    logits = [b+sum(a*v for a,v in zip(w,z)) for w,b in zip(head['coef'],head['bias'])]
    exp = [math.exp(v-max(logits)) for v in logits]
    return [v/sum(exp) for v in exp]

def estimate(messages):
    chars = 0
    for m in messages:
        v = m.get('content') or ''
        chars += len(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False))
        chars += len(json.dumps(m.get('tool_calls') or [],ensure_ascii=False))+40
    return math.ceil(chars/3.5)+256

def bill(i, prompt, output, read=0, *, write_all=False):
    prices = PRICES[TIERS[i]]
    read = min(prompt,max(read,0))
    # Anthropic explicit caching, others use ordinary input price on misses.
    key = 'cache_write_per_m' if i==3 or write_all else 'input_per_m'
    return ((prompt-read)*prices[key] + read*prices['cache_read_per_m']
            + output*prices['output_per_m'])/1e6

def prefix(snapshot, i):
    view = snapshot.get(TIERS[i])
    if view is not None and view.last_call_ts is not None:
        if 0 <= snapshot.now_ts-view.last_call_ts <= snapshot.wallclock_ttl_sec:
            return view.prefix_token_count
    return 0

class TierRouter:
    """No cross-task state. Infer last choice from harness cache timestamps."""
    def __init__(self, variant='local', mode='aware', tau=.3, margin=.06,
                 scale=.06, cap=.25):
        self.variant, self.mode = variant,mode
        self.tau,self.margin,self.scale,self.cap = map(float,(tau,margin,scale,cap))
        if variant not in ('full','clip','local') or mode not in ('raw','sticky','aware','guard'):
            raise ValueError('unknown policy')
        if not (0 < self.tau <= 1 and 0 <= self.margin < 1 and self.scale>0 and self.cap>=0):
            raise ValueError('invalid routing parameter')

    def pick(self, ctx, probabilities, tokens):
        ids = [i for i,m in enumerate(TIERS) if m in ctx.available_models]
        if not ids:
            raise ValueError('no supported model in pool')
        snap = ctx.cache_state
        calls = [(v.last_call_ts,i) for i in ids if (v:=snap.get(TIERS[i])) is not None
                 and v.last_call_ts is not None and prefix(snap,i)>0]
        prev = max(calls)[1] if calls and ctx.step_index>0 else None
        cost = {i:bill(i,tokens,350,prefix(snap,i) if ctx.step_index else 0) for i in ids}
        limit = ctx.run_config.budget_usd
        remaining = limit-ctx.budget_so_far_usd if limit>0 else math.inf
        affordable = [i for i in ids if cost[i]<=remaining]
        if not affordable:
            return min(ids,key=cost.get),'budget'
        ids = affordable
        if self.mode=='guard' and self.cap>0:
            # Soft total spend limit on upgrades. Preserve access to the base.
            ids = [i for i in ids if i==ids[0] or ctx.budget_so_far_usd+cost[i]<=self.cap]
        for i,nxt in zip(ids,ids[1:]):
            threshold = self.tau
            if self.mode!='raw' and prev is not None:
                threshold += self.margin if prev>i else -self.margin
            if self.mode in ('aware','guard'):
                # Penalize a costly upgrade including cold input. A warm alternative
                # can erase this penalty. The scale is a tuning knob, not a payoff.
                threshold -= max(0.,cost[nxt]-cost[i])/self.scale
            if sum(probabilities[:i+1]) >= min(1.,max(0.,threshold)):
                return i,self.mode
        return ids[-1],self.mode

    def select(self, ctx):
        p = predict(vector(ctx.messages),self.variant)
        i,reason = self.pick(ctx,p,estimate(ctx.messages))
        return RouterDecision(TIERS[i],f'p15 {self.variant} {reason} tier={i} high={p[3]:.5f}')
