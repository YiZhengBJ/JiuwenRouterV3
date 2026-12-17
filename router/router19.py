"""P1.9. Static local head + progress-aware routing. Only prefix evidence is used."""
from dataclasses import dataclass,field
import re,threading,math
from tier_features import tool_commands,flatten_content,command_categories
from tier_router import TIERS,bill,predict,estimate,vector,prefix,RouterDecision
from router_d import observe,fp
from router18 import assess

D,M,G,O=range(4)
OUT=(340,1140,460,220)
BOOT=re.compile(r'(?im)^\s*(?:ModuleNotFoundError:|ImportError:|.*command not found|.*No module named |.*no tests ran\b|.*collected 0 items|.*unrecognized arguments:)')
WRITE=re.compile(r'\.write(?:_text|_bytes)?\s*\(|open\([^\n]+,[ ]*["\x27][wa]|\bsed\s+-\w*i\b')
PASS=re.compile(r'(?im)^(?:OK(?:\s|$)|.*\b[1-9]\d* passed\b)')
STRIP=re.compile(r'\x1b\[[0-9;]*m|/testbed/|\b\d+\.\d+s\b')
NUM=re.compile(r'\d+')
TAIL=re.compile(r'\s*\|\s*(?:head|tail|grep)\b.*$',re.S)

@dataclass(frozen=True)
class Mark:
    exact:bytes
    template:bytes
    feedback:bytes
    kind:str
    edit:bool
    passed:bool
    fault:bytes
    back:bool

def mark(messages,e):
    cmd='\n'.join(tool_commands([messages[0]])).strip()
    text='\n'.join(flatten_content(m.get('content')) for m in messages[1:] if m.get('role')=='tool')
    pack=e.pack or bool(re.search(r'^(?:cat|head|tail) (?:\./)?patch\.txt\b',cmd))
    back=e.rollback or bool(re.search(r'\b(?:cp|mv)\s+\S+\.(?:bak|orig)\s+\S+\.py\b',cmd))
    change=back or e.change or bool(WRITE.search(cmd))
    execute=e.run and (not e.inspect or bool(re.search(r'&&\s*python',cmd)))
    cats=command_categories(cmd)
    boot=execute and bool(BOOT.search(text)) and not e.test_failed
    failed=execute and (e.test_failed or e.exit_failed or bool(e.fail and 'Traceback (most recent call last)' in text))
    kind=('pack' if pack else 'setup' if boot else 'failure' if failed else
          'implementation' if change else 'diagnosis' if e.source else 'verify' if execute else
          'setup' if 'install' in cats else 'read' if e.inspect or 'vcs' in cats else 'other')
    literal=' '.join(STRIP.sub('',cmd).split())
    template=NUM.sub('#',TAIL.sub('',literal))
    result=' '.join(STRIP.sub('',text).split())
    # Tests retain exact names, assertion values and status. Numeric path changes
    # qualify as enumeration only together with repeated feedback.
    return Mark(fp(literal+'\0'+result),fp(template),fp(result),kind,change,
                execute and not failed and not boot and bool(PASS.search(text)),
                fp(e.fail or result[-400:]) if failed or boot else b'',back)

def warning(marks):
    if not marks or marks[-1].kind=='pack': return ''
    a=marks[-1]
    w=marks[-12:]
    tail=[]
    for b in reversed(w):
        if b.kind=='pack' or (b.edit and not a.edit):break
        tail.append(b)
    if a.kind=='setup' and a.fault and sum(x.kind=='setup' and x.fault==a.fault for x in tail)>=2:
        return 'bootstrap'
    if sum(x.exact==a.exact for x in tail)>=3:return 'repeat'
    if len(tail)>=6 and [x.exact for x in tail[:2]]*3==[x.exact for x in tail[:6]]:
        return 'cycle'
    if not a.edit and a.kind not in ('verify','failure','setup'):
        like=[x for x in tail if x.template==a.template and x.feedback==a.feedback]
        if len(like)>=4:return 'enumerate'
    if a.kind=='failure' and a.fault:
        same=[j for j,t in enumerate(w) if t.fault==a.fault]
        if len(same)>=2 and any(t.edit for t in w[same[-2]+1:-1]):return 'repair'
    if a.back and len(w)>=8 and sum(t.back for t in w)>=2 and sum(t.edit for t in w)>=3:return 'rollback'
    if len(tail)>=10 and len({t.feedback for t in tail})<=3 and not a.passed:return 'stale'
    if len(marks)>=20 and not any(t.edit or t.passed or t.kind=='pack' for t in marks[-20:]):
        if max(sum(x.template==t.template for x in marks[-20:]) for t in marks[-20:])>=9:return 'search'
    return ''

def route_cost(i,n,out,read=0):
    # DeepInfra probe prices, not the leaderboard's much cheaper DS cached rate.
    if i==D:return (.26*n-.13*min(n,max(read,0))+.38*out)/1e6
    return bill(i,n,out,read)

@dataclass
class State:
    last:int=-1
    step:int=-1
    streak:int=0
    decision:object=None
    blocked:list=field(default_factory=lambda:[0]*3)
    seq:list=field(default_factory=list)
    out:list=field(default_factory=lambda:list(OUT))
    opus:float=0.
    rescued:bool=False
    last_break:int=-50
    last_opus:int=-50
    seen:int=0
    alarm:int=0

def update_usage(s,ctx):
    # Only observations newly returned by the engine. No retained message references.
    for a in ctx.messages[s.seen:]:
        if a.get('role')!='assistant':continue
        sw=(a.get('extra') or {}).get('swerouter') or {}
        mid=sw.get('model_id')
        i=TIERS.index(mid) if mid in TIERS else s.last
        if i<0: continue
        out=(sw.get('usage') or {}).get('output_tokens')
        if isinstance(out,(float,int)) and 0<out<100000:
            s.out[i]=round(.75*s.out[i]+.25*min(4096,out))
    s.seen=len(ctx.messages)

class Router19:
    def __init__(self):
        self.lock=threading.RLock()
        self.states={}

    def select(self,ctx):
        messages=ctx.messages
        p=predict(vector(messages),'local')
        tokens=estimate(messages)
        events=observe(messages)
        offsets=[j for j,a in enumerate(messages) if a.get('role')=='assistant']+[len(messages)]
        offsets=offsets[-21:]
        marks=[mark(messages[i:j],e) for i,j,e in zip(offsets,offsets[1:],events[-20:])]
        with self.lock:
            key=ctx.instance_id
            if ctx.step_index==0:self.states[key]=State()
            s=self.states.setdefault(key,State())
            if s.step==ctx.step_index:return s.decision
            update_usage(s,ctx)
            s.decision=self.choose(ctx,p,events,marks,tokens,s)
            s.step=ctx.step_index
            return s.decision

    def choose(self,ctx,p,events,marks,tokens,s):
        step=ctx.step_index
        a=marks[-1] if marks else None
        phase=a.kind if a else 'start'
        stall=warning(marks)
        gate=assess(events,p[3])[1] if a and phase in ('failure','diagnosis','implementation') else ''
        if gate=='repair' and phase!='failure':gate=''
        if any(t.kind=='pack' for t in marks[-4:]) and not any(t.edit or t.fault for t in marks[-3:]):gate=''
        cfg=ctx.run_config
        remaining=cfg.budget_usd-ctx.budget_so_far_usd if cfg.budget_usd>0 else math.inf
        enough=not cfg.max_steps or step+3<cfg.max_steps
        available=[i for i in range(3) if TIERS[i] in ctx.available_models]
        if not available:raise ValueError('ordinary model required')
        pressure=tokens*1.20+1024>163840
        # Avoid DS at the observed request ceiling. G is the long-context escape.
        if pressure:
            available=[k for k in available if k!=D] or available
            if tokens*1.10>=185000 and G in available:available=[G]
        reads=[min(tokens,prefix(ctx.cache_state,k)) if step else 0 for k in range(4)]
        costs=[route_cost(k,tokens,s.out[k],.85*reads[k]) for k in range(4)]
        cold=route_cost(O,tokens,max(240,s.out[O]))
        opts=[k for k in available if costs[k]<=remaining] or [min(available,key=costs.__getitem__)]
        why='normal'
        choice=None
        # Persistent warning: quarantine the source, don't switch on every token.
        s.alarm=s.alarm+1 if stall else 0
        cooldown=12 if s.alarm>6 else 6
        broken=bool(stall and step-s.last_break>=cooldown and s.last in opts and len(opts)>1)
        if broken:
            s.blocked[s.last]=step+cooldown+2
            s.last_break=step
        free=[k for k in opts if s.blocked[k]<=step]
        if free: opts=free
        elif broken:opts=[k for k in opts if k!=s.last]
        rescue=stall in ('repair','rollback','repeat','cycle','stale','enumerate','search')
        if (TIERS[O] in ctx.available_models and not pressure and enough and not s.rescued
              and step-s.last_opus>=7 and cold+min(costs[k] for k in opts)<remaining
              and s.opus+cold<=.145):
            if rescue and cold<=.11 and phase!='setup' and (broken or s.streak>=3):
                choice,why=O,'rescue'
                s.rescued=True
            elif not stall and gate and s.last_opus<0 and cold<=.075:
                choice,why=O,'active'
        if choice is None:
            if broken: why='escape'
            # Avoid a long series of costly turns in a repetitive history.
            if s.alarm>=5 and D in opts and not broken:
                opts=[D]
            risk={'start':.14,'setup':.17,'pack':.10,'read':.20,'verify':.36,
                  'other':.28,'diagnosis':.48,'implementation':.85,'failure':1.0}[phase]
            if phase=='diagnosis' and any(t.fault or t.edit for t in marks[-10:]):risk=.56
            if stall or s.last==O:risk=max(.85,risk)
            # Avoid a long Gemini tail, allow a short coherent edit or verification window.
            recent=s.seq[-10:]
            if s.last in opts and s.streak<2 and s.last in (M,G) and not broken and phase not in ('pack','setup') and tokens<60000:
                opts=[s.last]
            if G in opts and len(opts)>1 and (recent.count(G)>=3 or tokens>65000):
                opts.remove(G)
            if s.last==M and s.streak>=5 and M in opts and D in opts and phase in ('read','setup','other'):
                opts.remove(M)
            sw=sum(i!=j for i,j in zip(recent,recent[1:]))
            def loss(k):
                gap=sum((q-k)*p[q] for q in range(k+1,4))
                switch=(.21 if sw>=3 else .125) if s.last in (D,M,G) and k!=s.last else 0.
                # Pay for the next three calls with the observed completion length.
                forecast=costs[k]+2*route_cost(k,tokens+900,s.out[k],.85*tokens)
                cost=min(.32,forecast*8)
                return risk*gap+(0,.59,1.31)[k]+cost+switch
            choice=min(opts,key=loss)
        if choice==O:
            s.opus+=cold
            s.last_opus=step
        s.streak=s.streak+1 if choice==s.last else 1
        s.last=choice
        s.seq.append(choice)
        return RouterDecision(TIERS[choice],f'p19 {why} phase={phase} stall={stall or "none"} '
            f'gate={gate or "none"} high={p[3]:.3f} O_est={cold:.5f} '
            f'ctx={tokens} pressure={int(pressure)} tier={choice}')
