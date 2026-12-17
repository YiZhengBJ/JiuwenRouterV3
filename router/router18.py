"""P1.8. Keep P1.7 ordinary routing, constrain proactive Opus and promote earlier rescue."""
from router_d import RouterD, signals
from tier_router import bill, prefix, TIERS, RouterDecision
from progress_signals import progress_loop


def failed_run(e):
    return bool(e.run and e.fail and not e.inspect and not e.env and (e.exit_failed or e.test_failed))


def assess(events, high):
    loop, ready, _, phase = signals(events, high)
    window = events[-10:]
    e = window[-1] if window else None
    new = bool(e and all(t.result != e.result for t in window[:-1]))
    changed = any(t.change and not t.env for t in window)
    evidence = any(t.run and t.fail and not t.env for t in events)
    if not e or e.pack or e.env:
        return '', '', phase, new, changed, evidence
    # After packaging, require a failed validation or a fresh modification to reopen.
    for prior in reversed(window):
        if prior.change or failed_run(prior):
            break
        if prior.pack:
            return '', '', phase, new, changed, evidence
    if loop in ('failure', 'oscillation') and e.inspect:
        loop = ''
    if not loop:
        if sum(t.cmd == e.cmd and t.result == e.result for t in window) >= 3:
            loop = 'stuck'
        elif not e.inspect and e.fail and changed and sum(t.fail == e.fail for t in window) >= 3:
            loop = 'failed_repair'
        elif (failed_run(e) and
              any(a.fail == e.fail and failed_run(a) and
                  any(b.production for b in window[j+1:-1]) for j,a in enumerate(window[:-1]))):
            loop = 'repair_retry'
        else:
            loop = progress_loop(events)
    gate = ''
    sources = len({t.result for t in window if t.source})
    reproduced = any(failed_run(t) for t in events[-18:])
    if ready and e.source and sources >= 2 and high >= .80 and (reproduced or (sources >= 4 and high >= .90)):
        gate = 'localized'
    if (new and failed_run(e) and sources and high >= .75
            and any(t.production and not t.env for t in window[:-1])):
        gate = 'repair'
    return loop, gate, phase, new, changed, evidence


class Router18(RouterD):
    def __init__(self):
        super().__init__(horizon=5, active_cap=.10, rescue_cap=.15)

    def choose(self, ctx, p, events, tokens, state):
        loop, gate, phase, new, changed, evidence = assess(events, p[3])
        cfg = ctx.run_config
        h = min(self.h, max(1, cfg.max_steps - ctx.step_index)) if cfg.max_steps else self.h
        left = cfg.budget_usd - ctx.budget_so_far_usd if cfg.budget_usd > 0 else float('inf')
        costs = [bill(i, tokens, 350, prefix(ctx.cache_state, i) if ctx.step_index else 0)
                 for i in range(4)]
        eligible = [i for i in range(3) if TIERS[i] in ctx.available_models]
        if not eligible:
            raise ValueError('P1.8 requires an ordinary model')
        ids = [i for i in eligible if costs[i] <= left] or [min(eligible, key=costs.__getitem__)]
        # If proactive was skipped, transfer part of that allowance to rescue.
        # Rescue closes both slots. Reserve at least one ordinary follow-up.
        cap = (self.caps[1] if state.active else .18) if loop else self.caps[0]
        block = 'none'
        why = 'normal'
        i = None
        if loop or gate:
            if state.rescue or (not loop and state.active):
                block = 'used'
            elif TIERS[3] not in ctx.available_models:
                block = 'unavailable'
            elif state.last == 3 or ctx.step_index - state.last_opus < 4:
                block = 'cooldown'
            elif h < 2 or costs[3] + min(costs[k] for k in ids) > left:
                block = 'budget'
            elif costs[3] > cap:
                block = 'price'
            else:
                i = 3
                state.last_opus = ctx.step_index
                if loop:
                    state.rescue = True
                    why = 'rescue'
                else:
                    state.active = True
                    why = 'active'

        weight = {'start':.15, 'environment':.22, 'pack':.18, 'read':.28,
                  'verify':.47, 'other':.39, 'diagnosis':.50,
                  'implementation':.82, 'failure':1.00}[phase]
        if phase == 'diagnosis' and (evidence or changed or p[3] >= .84):
            weight = .76
        if state.last == 3 and phase not in ('environment','pack'):
            weight = max(weight, .90)
        if loop:
            weight = 1.0
        if i is None:
            if loop and state.last in ids and len(ids) > 1:
                # Merge adjacent warnings, but never pin one ordinary model indefinitely.
                if ctx.step_index - max(state.last_break, state.last_opus) >= 4 or state.streak >= 10:
                    ids.remove(state.last)
                    why = 'break_loop'
                else:
                    # Give the new model time to finish a repair before forcing another switch.
                    ids = [state.last]
                    why = 'hold'
                state.last_break = ctx.step_index
            elif state.last == 2 and state.streak >= 3 and 2 in ids and len(ids) > 1:
                if not (new and phase in ('failure','implementation')):
                    ids.remove(2)
                    why = 'release'
            forecast = [costs[k] + sum(bill(k, tokens+1000*j, 350, tokens+1000*(j-1))
                                       for j in range(1,h)) for k in range(3)]
            floor = min(forecast[k] for k in ids)
            def loss(k):
                gap = sum((q-k)*p[q] for q in range(k+1,4))
                cache_cost = min(.10, (forecast[k]-floor)/.12)
                switch = .035 if state.last in (0,1,2) and state.last != k else 0.
                return weight*gap + (0,.50,1.065)[k] + cache_cost + switch
            i = min(ids, key=loss)
        state.streak = state.streak + 1 if i == state.last else 1
        state.last = i
        return RouterDecision(TIERS[i], f'p18 {why} phase={phase} stall={loop or "none"} '
                              f'high={p[3]:.5f} weight={weight:.3f} O_est={costs[3]:.5f} tier={i} '
                              f'gate={gate or "none"} block={block} cap={cap:.2f}')
