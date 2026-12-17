"""P1.6-D: local Static features, short-horizon routing and two distinct Opus events."""
from dataclasses import dataclass
from progress_signals import search_target,touches_source
from collections import Counter
import hashlib
import re
import threading
from tier_router import TIERS, bill, estimate, prefix, predict, vector, RouterDecision
from tier_features import tool_commands, command_categories, flatten_content

ENV=re.compile(r'ModuleNotFoundError|ImportError:|command not found|Permission denied|No such file or directory|No matching distribution|Unable to locate package|collected 0 items|no tests ran',re.I)
FAIL=re.compile(r'(?im)^\s*(?:FAIL(?:URE|ED)?\b|ERROR\b|[\w.]+(?:Error|Exception)\b|Traceback \(most recent call last\)|\d+ failed\b)[^\n]*')
CODE=re.compile(r'(?m)^\s*(?:\d+[: -]\s*)?(?:def |class |async def |return |if |from \w+ import |import |self\.)')
ROLL=re.compile(r'\bgit\s+(?:checkout|restore|reset)\b')
SOURCE=re.compile(r'(?:^|\s)(?:[\w.-]+/)+[\w.-]+\.py\b')
PACK=re.compile(r'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT|git diff[^\n]*>\s*patch.txt')
def fp(s):
    return hashlib.blake2s(s.encode(),digest_size=12).digest()

@dataclass(frozen=True)
class Event:
    cmd: bytes
    result: bytes
    fail: str
    env: bool
    source: bool
    change: bool
    rollback: bool
    run: bool
    inspect: bool
    pack: bool
    target: str = ""
    production: bool = False
    exit_failed: bool = False
    test_failed: bool = False

def observe(messages):
    calls=[j for j,m in enumerate(messages) if m.get('role')=='assistant']
    ans=[]
    for j,off in enumerate(calls):
        cmd='\n'.join(tool_commands([messages[off]]))
        text='\n'.join(flatten_content(m.get('content')) for m in messages[off+1:calls[j+1] if j+1<len(calls) else None] if m.get('role')=='tool')
        categories=command_categories(cmd)
        env=bool(ENV.search(text))
        errors=FAIL.findall(text)
        failure=re.sub(r'\s+',' ',errors[-1].strip())[:170] if errors else ''
        rollback=bool(ROLL.search(cmd))
        change='edit' in categories or rollback or bool(re.search(r'\bpatch -p|\.write_text\(',cmd))
        inspect='inspect' in categories and not change
        source=inspect and bool(SOURCE.search(cmd) and CODE.search(text)) and not env
        run=bool(categories & {'test','repro'} or re.search(r'\bpython[\d.]*\s+',cmd))
        ans.append(Event(fp(cmd.strip()),fp(text),failure,env,source,change,rollback,
                         run,inspect,bool(PACK.search(cmd)),
                         search_target(cmd) if inspect else "",
                         change and not rollback and touches_source(cmd),
                         bool(re.search(r'<returncode>\s*-?[1-9]\d*\s*</returncode>',text)),
                         bool(re.search(r'(?im)^\s*(?:FAILED \(|FAILED .*::|[1-9]\d* failed\b)',text))))
    return ans

def signals(events,p_high):
    if not events:
        return '',False,0.,'start'
    e=events[-1]
    w=events[-10:]
    prior=w[:-1]
    loop=''
    if e.fail and not e.env:
        same=[i for i,a in enumerate(w) if a.fail==e.fail and not a.env]
        exact=[i for i,a in enumerate(w) if a.result==e.result]
        if len(exact)>=3 and any(a.change for a in w[exact[-3]+1:]):
            loop='failure'
        elif len(same)>=3 and sum(a.rollback or a.change for a in w[same[-3]:])>=2:
            loop='oscillation'
    pairs=[(a.cmd,a.result) for a in w]
    if not loop and len(pairs)>=4 and pairs[-2:]==pairs[-4:-2] and not e.env and any(a.change or a.fail or a.run for a in w[-2:]):
        loop='cycle'
    if not loop and len(pairs)>=3 and len(set(pairs[-3:]))==1 and not e.env:
        loop='repeat'
    new=all(a.result!=e.result for a in prior)
    sources=len({a.result for a in events if a.source})
    repro=any(a.run and a.fail and not a.env for a in events)
    decision=(e.source and (sources>=2 or repro)) or (e.run and bool(e.fail) and sources>0)
    evidence=min(1.,.35*min(2,sources)+.65*repro)
    score=.4*p_high+.3*decision+.2*evidence+.1*new
    ready=decision and evidence>=.7 and new and not e.env and not e.pack and score>=.80
    phase=('pack' if e.pack else 'environment' if e.env else 'failure' if e.fail else
           'implementation' if e.change else 'diagnosis' if e.source else
           'verify' if e.run else 'read' if e.inspect else 'other')
    return loop,ready,score,phase

@dataclass
class State:
    active: bool=False
    rescue: bool=False
    last: int=-1
    streak: int=0
    step: int=-1
    decision: object=None
    last_opus: int=-100
    last_break: int=-100

class RouterD:
    def __init__(self,horizon=5,active_cap=.10,rescue_cap=.15):
        self.h=int(horizon)
        self.caps=(float(active_cap),float(rescue_cap))
        if not 1<=self.h<=10 or not all(0<=x<=3 for x in self.caps):
            raise ValueError('invalid parameters')
        self.states={}
        self.lock=threading.RLock()

    def select(self,ctx):
        # Use only prior messages. No benchmark labels or task-specific features.
        p=predict(vector(ctx.messages),'local')
        events=observe(ctx.messages)
        tokens=estimate(ctx.messages)
        with self.lock:
            if ctx.step_index==0:
                self.states[ctx.instance_id]=State()
            state=self.states.setdefault(ctx.instance_id,State())
            if state.step==ctx.step_index:
                return state.decision
            choice=self.choose(ctx,p,events,tokens,state)
            state.step=ctx.step_index
            state.decision=choice
            return choice

    def choose(self,ctx,p,events,tokens,state):
        loop,ready,score,phase=signals(events,p[3])
        cfg=ctx.run_config
        left=cfg.budget_usd-ctx.budget_so_far_usd if cfg.budget_usd>0 else float('inf')
        h=max(1,min(self.h,cfg.max_steps-ctx.step_index)) if cfg.max_steps else self.h
        avail=[i for i,m in enumerate(TIERS) if m in ctx.available_models]
        if not avail or not any(i<3 for i in avail):
            raise ValueError('P16D needs a non-Opus model')
        price=[bill(i,tokens,350,prefix(ctx.cache_state,i) if ctx.step_index else 0) for i in range(4)]
        ids=[i for i in avail if i<3 and price[i]<=left]
        if not ids:
            ids=[min((i for i in avail if i<3),key=lambda i:price[i])]
        i=None
        reason='normal'
        allowed=3 in avail and state.last!=3 and price[3]<=left
        if loop and not state.rescue and allowed and price[3]<=self.caps[1]:
            state.rescue=True
            i,reason=3,'rescue'
        elif not loop and ready and not state.active and allowed and price[3]<=self.caps[0]:
            state.active=True
            i,reason=3,'active'
        if i is None:
            risk={'start':.001,'read':.006,'environment':.008,'pack':.004,
                  'other':.019,'diagnosis':.044,'implementation':.055,
                  'failure':.080,'verify':.024}[phase]
            def loss(k):
                future=sum(bill(k,tokens+1000*j,350,tokens+1000*(j-1)) for j in range(1,h))
                return (price[k]+future+(.0008 if state.last in (0,1,2) and state.last!=k else 0)
                        +risk*sum(p[k+1:]))
            if loop and state.last in ids and len(ids)>1:
                ids.remove(state.last)
                reason='break_loop'
            elif state.last==2 and state.streak>=3 and 2 in ids and len(ids)>1:
                new=bool(events) and all(a.result!=events[-1].result for a in events[-10:-1])
                if not (new and phase in ('failure','diagnosis','implementation')):
                    ids.remove(2)
                    reason='release'
            i=min(ids,key=loss)
        state.streak=state.streak+1 if i==state.last else 1
        state.last=i
        return RouterDecision(TIERS[i],f'p16d {reason} phase={phase} stall={loop or "none"} high={p[3]:.5f} proactive={score:.4f} O_est={price[3]:.5f} tier={i}')
